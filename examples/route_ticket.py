"""Use the decider to suggest a support team and score same-day urgency."""

import argparse
import json
import os
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ticket", nargs="?", help="ticket text (defaults to the bundled example)")
    parser.add_argument("--url", default=os.environ.get("DECIDER_URL", "http://localhost:8080"),
                        help="decider base URL (defaults to DECIDER_URL or http://localhost:8080)")
    args = parser.parse_args()

    sample = Path(__file__).with_name("ticket-routing.json")
    payload = json.loads(sample.read_text(encoding="utf-8"))
    if args.ticket is not None:
        payload["state"] = args.ticket

    request = Request(
        f"{args.url.rstrip('/')}/v1/systemone",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    if api_key := os.environ.get("DECIDER_API_KEY"):
        request.add_unredirected_header("Authorization", f"Bearer {api_key}")

    try:
        with urlopen(request, timeout=30) as response:
            result = json.load(response)
    except HTTPError as error:
        parser.exit(1, f"Decider returned HTTP {error.code}: {error.reason}\n")
    except (URLError, TimeoutError) as error:
        parser.exit(1, f"Decider request failed: {error}\n")
    except (json.JSONDecodeError, UnicodeDecodeError) as error:
        parser.exit(1, f"Decider did not return valid JSON: {error}\n")

    try:
        team = result["answers"]["team"]
        urgency = result["answers"]["urgent"]["noul"]
        route = f"Suggested team: {team['choice']} (confidence score: {team['confidence']:.4f})"
        same_day = f"Same-day reply score: {urgency:.4f}"
    except (KeyError, TypeError, ValueError) as error:
        parser.exit(1, f"Decider response did not contain usable routing answers: {error}\n")
    print(route)
    print(same_day)


if __name__ == "__main__":
    main()
