"""Confirm manuscript DOIs against Crossref."""

import argparse
import json
import re
import urllib.parse
import urllib.request
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bib", type=Path, nargs="?",
                        default=Path("manuscript/references.bib"))
    args = parser.parse_args()
    dois = re.findall(r"doi\s*=\s*\{([^}]+)\}", args.bib.read_text(), re.I)
    for doi in dois:
        url = "https://api.crossref.org/works/" + urllib.parse.quote(doi)
        with urllib.request.urlopen(url, timeout=20) as response:
            message = json.load(response)["message"]
        title = message.get("title", [""])[0]
        year = message.get("published", {}).get("date-parts", [[""]])[0][0]
        print(f"OK {doi} | {year} | {title}")


if __name__ == "__main__":
    main()
