import io
import tempfile
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch
from fastapi.testclient import TestClient
from docx import Document
import app

class AccessTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        db = patch.object(app,"DB",temp.name+"/test.sqlite3")
        db.start()
        self.addCleanup(db.stop)
        output = io.StringIO()
        with redirect_stdout(output):
            app.init()
        self.keys = dict(line.split() for line in output.getvalue().splitlines())
        self.client = TestClient(app.app,headers={"X-AuthTrace":"1"})

    def login(self,role):
        res = self.client.post("/login",data=dict(role=role,password=self.keys[role]))
        self.assertEqual(res.status_code,200)

    def ask(self):
        return self.client.post("/ask",data={"question":"Alpha project budget board payroll"}).json()

    def test_access(self):
        self.assertEqual(self.client.get("/state").status_code,401)
        self.login("Student")
        self.assertEqual(self.client.post("/policy",data=dict(doc=1,policy="Public")).status_code,403)
        self.assertEqual(self.client.get("/benchmark").status_code,403)
        self.assertEqual(len(self.client.get("/state").json()["docs"]),2)
        with patch("app.generate",return_value=[s[2] for s in app.SEED]+["unsupported"]) as gen:
            result = self.ask()
            self.assertTrue(all(r["doc"] in (1,4) for r in gen.call_args.args[1]))
            self.assertEqual(result["action"],"Partial")
            self.assertEqual({c["doc"] for c in result["claims"]},{1,4})
        self.client.post("/logout")
        self.assertEqual(self.client.get("/state").status_code,401)

    def test_revocation(self):
        self.login("Board")
        def revoke(q,context,model):
            with app.database() as db:
                db.execute("update docs set policy='Finance' where id=2")
            return [app.SEED[1][2]]
        with patch("app.generate",side_effect=revoke):
            self.assertEqual(self.ask()["action"],"Blocked")

    def test_upload(self):
        self.login("Admin")
        data = io.BytesIO()
        doc = Document()
        doc.add_paragraph("Alpha payroll records.")
        doc.save(data)
        result = self.client.post("/upload",data={"policy":"Finance"},
            files={"file":("notes.docx",data.getvalue())})
        self.assertEqual(result.status_code,200)
        self.assertEqual(len(self.client.get("/benchmark").json()),45)
        self.login("Finance")
        self.assertIn("notes.docx",str(self.ask()))
        self.login("Student")
        self.assertNotIn("notes.docx",str(self.ask()))
