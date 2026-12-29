import requests, json

checks = [
    ("Zheng Science 2021", "10.1126/science.abe6474"),
    ("Kumar Cancer Discov 2022", "10.1158/2159-8290.CD-21-0683"),
    ("Qiu STTT 2023", "10.1038/s41392-023-01622-1"),
    ("Newman CIBERSORT 2015", "10.1038/nmeth.3337"),
    ("Luca Cell 2021", "10.1016/j.cell.2021.09.014"),
]
for label, doi in checks:
    r = requests.get(f"https://api.crossref.org/works/{doi}", timeout=12)
    if r.status_code == 200:
        it = r.json()["message"]
        auth = it["author"][0]["family"]
        yr = it["issued"]["date-parts"][0][0]
        j = (it.get("short-container-title") or it.get("container-title") or [""])[0]
        v = it.get("volume", ""); i = it.get("issue", ""); p = it.get("page", "")
        title = it["title"][0]
        print(f"OK | {label} | {auth} ({yr}) | {j} {v}({i}):{p} | {doi} | {title}")
    else:
        print(f"MISS | {label} | HTTP {r.status_code} | {doi}")
