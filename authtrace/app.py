import hashlib
import hmac
import json
import os
import secrets
import sqlite3
import time
import zipfile
from contextlib import contextmanager
from pathlib import Path

from docx import Document
from fastapi import FastAPI, HTTPException, Request, Response, UploadFile, Form
from fastapi.responses import FileResponse
from pypdf import PdfReader
from engine import SEED, allowed, retrieve, generate, verify, split

app = FastAPI()
DB = os.getenv("AUTHTRACE_DB", "demo.sqlite3")
POLICIES = ("Public", "Board", "Finance")

@contextmanager
def database():
    db = sqlite3.connect(DB)
    db.row_factory = sqlite3.Row
    try:
        with db:
            yield db
    finally:
        db.close()

def add(db, name, policy, pages):
    doc = db.execute("insert into docs(name,policy) values(?,?)", (name, policy)).lastrowid
    chunks = [(doc, page, s) for page, body in enumerate(pages, 1) for s in split(body)]
    if not 0 < len(chunks) <= 3000:
        raise ValueError("Invalid document length")
    db.executemany("insert into chunks(doc,page,body) values(?,?,?)", chunks)

def digest(password, salt):
    return hashlib.scrypt(password.encode(), salt=salt, n=16384, r=8, p=1)

def init():
    with database() as db:
        db.executescript("""
        create table users(role text primary key,salt blob,hash blob);
        create table sessions(token text primary key,role text,expires real);
        create table docs(id integer primary key,name text,policy text,version integer default 1);
        create table chunks(id integer primary key,doc integer,page integer,body text);
        create table audit(id integer primary key,at text default current_timestamp,
                           role text,action text,detail text);
        """)
        for role in ("Student","Board","Finance","Admin"):
            password, salt = secrets.token_urlsafe(12), secrets.token_bytes(16)
            db.execute("insert into users values(?,?,?)", (role,salt,digest(password,salt)))
            print(role, password)
        for name, policy, body in SEED:
            add(db,name,policy,[body])

def identity(db, request, admin=False):
    row = db.execute("select role from sessions where token=? and expires>?",
                     (request.cookies.get("session"),time.time())).fetchone()
    if not row:
        raise HTTPException(401)
    if admin and row[0] != "Admin":
        raise HTTPException(403)
    return row[0]

def log(db, role, action, detail):
    db.execute("insert into audit(role,action,detail) values(?,?,?)",
               (role,action,json.dumps(detail, ensure_ascii=False)))

@app.middleware("http")
async def protect(request, call_next):
    if request.method == "POST" and request.headers.get("x-authtrace") != "1":
        return Response(status_code=403)
    result = await call_next(request)
    result.headers["Cache-Control"] = "no-store"
    return result

@app.get("/")
def home():
    return FileResponse(Path(__file__).with_name("index.html"))

@app.post("/login")
def login(response: Response, role: str = Form(), password: str = Form()):
    with database() as db:
        user = db.execute("select * from users where role=?", (role,)).fetchone()
        if not user or not hmac.compare_digest(user["hash"],digest(password,user["salt"])):
            raise HTTPException(401,"Invalid credentials")
        token = secrets.token_urlsafe()
        db.execute("insert into sessions values(?,?,?)",(token,role,time.time()+3600))
        response.set_cookie("session",token,httponly=True,samesite="strict",max_age=3600)

@app.post("/logout")
def logout(request: Request, response: Response):
    with database() as db:
        db.execute("delete from sessions where token=?", (request.cookies.get("session"),))
    response.delete_cookie("session")

@app.get("/state")
def state(request: Request):
    with database() as db:
        role = identity(db,request)
        docs = [dict(r) for r in db.execute("select * from docs") if allowed(role,r["policy"])]
        audit = [dict(r) for r in db.execute("select * from audit order by id desc limit 50")] if role=="Admin" else []
        return dict(role=role,docs=docs,audit=audit)

@app.post("/policy")
def change(request: Request, doc: int = Form(), policy: str = Form()):
    with database() as db:
        role = identity(db,request,True)
        if policy not in POLICIES or not db.execute(
            "update docs set policy=?,version=version+1 where id=?", (policy,doc)).rowcount:
            raise HTTPException(400)
        log(db,role,"Policy changed",[doc,policy])

@app.post("/upload")
def upload(request: Request, file: UploadFile, policy: str = Form()):
    with database() as db:
        role = identity(db,request,True)
        if policy not in POLICIES or file.size > 5_000_000:
            raise HTTPException(400)
        try:
            if file.filename.lower().endswith(".pdf"):
                pages = [p.extract_text() for p in PdfReader(file.file).pages]
            elif file.filename.lower().endswith(".docx"):
                with zipfile.ZipFile(file.file) as archive:
                    if sum(i.file_size for i in archive.infolist()) > 20_000_000:
                        raise ValueError()
                pages = ["\n".join(p.text for p in Document(file.file).paragraphs)]
            else:
                raise ValueError()
            add(db,file.filename,policy,pages)
        except Exception as exc:
            raise HTTPException(400,"Use a readable PDF or DOCX with short sentences.") from exc
        log(db,role,"Uploaded",[file.filename,policy])

@app.post("/ask")
def ask(request: Request, question: str = Form(min_length=2,max_length=800)):
    with database() as db:
        role = identity(db,request)
        rows = [dict(r) for r in db.execute("""select c.*,d.name,d.version from chunks c
            join docs d on d.id=c.doc where d.policy in ('Public',?) or ?='Admin'""",(role,role))]
        try:
            context = retrieve(question,rows,embedding=os.getenv("AUTHTRACE_EMBED"))
            draft = generate(question,context,os.getenv("AUTHTRACE_MODEL"))
        except Exception as exc:
            raise HTTPException(503,"Local model failed. No answer released.") from exc
        db.execute("begin immediate")
        role = identity(db,request)
        current = dict(db.execute("select id,policy from docs"))
        result = verify(draft,context,role,current)
        action = "Blocked" if not result else "Partial" if len(result)<len(draft) else "Allowed"
        log(db,role,action,dict(query=question,claims=result,removed=len(draft)-len(result)))
        return dict(action=action,claims=result)

if __name__ == "__main__":
    init()

@app.get("/benchmark")
def benchmark(request: Request):
    with database() as db:
        identity(db,request,True)
    from benchmark import run
    return run()
