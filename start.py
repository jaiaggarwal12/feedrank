"""
start.py — Launch FeedRank
Works on Windows, Linux, macOS.

Usage:
    python start.py

Then open: http://localhost:8000
"""
import os, sys, subprocess, webbrowser, time, socket

HERE = os.path.dirname(os.path.abspath(__file__))

def check_port(port):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        return s.connect_ex(("127.0.0.1", port)) != 0

def install_deps():
    req = os.path.join(HERE, "requirements.txt")
    print("Installing dependencies …")
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", req, "-q"])

def main():
    print("=" * 55)
    print("  FeedRank — Circadian Feed Intelligence System")
    print("=" * 55)

    if "--no-install" not in sys.argv:
        install_deps()

    if not check_port(8000):
        print("⚠  Port 8000 already in use. Stop other servers first.")
        sys.exit(1)

    backend = os.path.join(HERE, "backend")
    print("\nStarting server on http://localhost:8000 …")
    print("(First run takes ~30s to seed DB and train model)\n")

    env = os.environ.copy()
    env["PYTHONPATH"] = backend + os.pathsep + os.path.join(HERE, "ml") + os.pathsep + env.get("PYTHONPATH","")

    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "main:app",
         "--host", "0.0.0.0", "--port", "8000", "--reload",
         "--app-dir", backend],
        cwd=backend, env=env,
    )

    time.sleep(3)
    try:
        webbrowser.open("http://localhost:8000/frontend/index.html")
    except:
        pass

    print("Server running. Press Ctrl+C to stop.")
    try:
        proc.wait()
    except KeyboardInterrupt:
        proc.terminate()
        print("\nServer stopped.")

if __name__ == "__main__":
    main()
