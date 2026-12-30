"""Wait until the local backend is ready before opening the Windows UI."""

from time import sleep
import httpx


def main():
    with httpx.Client(timeout=2, trust_env=False) as client:
        for _ in range(90):
            try:
                response = client.get("http://127.0.0.1:8001/api/health")
                if response.is_success and response.json().get("status") == "healthy":
                    return
            except (httpx.HTTPError, ValueError):
                pass
            sleep(1)
    raise SystemExit("Check the LexIndia Backend window for startup errors.")


if __name__ == "__main__":
    main()
