"""Read-only Codabench web session for competition 17856 (pages, phases, kit files, forum). It never posts content.
Credentials come from CODABENCH_USERNAME and CODABENCH_PASSWORD in the environment and are never printed."""
import html
import os
import re

import requests

B = "https://www.codabench.org"
COMP, FORUM = 17856, 17546


def login():
    """Django form login. The only POST this module makes is the login form itself."""
    w = requests.Session()
    r = w.get(B + "/accounts/login/", timeout=120)
    m = re.search(r'name="csrfmiddlewaretoken" value="([^"]+)"', r.text)
    r = w.post(B + "/accounts/login/", data={"csrfmiddlewaretoken": m.group(1), "username": os.environ["CODABENCH_USERNAME"],
               "password": os.environ["CODABENCH_PASSWORD"]}, headers={"Referer": B + "/accounts/login/"}, timeout=120)
    if "sessionid" not in w.cookies:
        raise SystemExit("Codabench web login failed")
    w.headers["X-CSRFToken"] = w.cookies.get("csrftoken", "")
    return w


def competition(w):
    r = w.get(B + f"/api/competitions/{COMP}/", timeout=180)
    r.raise_for_status()
    return r.json()


def phase(w, pid):
    return next(p for p in competition(w)["phases"] if p["id"] == pid)


def my_submissions(w, pid):
    r = w.get(B + "/api/submissions/", params={"phase": pid, "mine": True}, timeout=180)
    r.raise_for_status()
    js = r.json()
    return js["results"] if isinstance(js, dict) else js


def forum_threads(w):
    """[(thread id, title, author, created, latest, n posts)] from the forum list page."""
    s = w.get(B + f"/forums/{FORUM}/", timeout=120).text
    out = []
    for row in re.findall(r"<tr[^>]*>(.*?)</tr>", s, re.S):
        tid = re.search(rf'/forums/{FORUM}/(\d+)/', row)
        cells = [re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", c))).strip() for c in re.findall(r"<td[^>]*>(.*?)</td>", row, re.S)]
        if tid and len(cells) >= 5:
            out.append((int(tid.group(1)), *cells[:5]))
    return out


def forum_posts(w, tid):
    """[(author, body)] of one thread, in page order."""
    s = w.get(B + f"/forums/{FORUM}/{tid}/", timeout=120).text
    names = re.findall(r'class="poster-name"><a href="/profiles/user/([^"]+)"', s)
    bodies = [html.unescape(b).strip() for b in re.findall(r'class="markdown-content" data-content="(.*?)">', s, re.S)]
    return list(zip(names, bodies))
