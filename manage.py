import argparse
import os
import secrets

from sqlalchemy import select

from image_quality_api.database import SessionLocal, init_db
from image_quality_api.models import Invite


def create_invite(email: str | None, base_url: str) -> None:
    init_db()
    code = secrets.token_urlsafe(32)
    normalized_email = email.strip().lower() if email else None

    with SessionLocal() as db:
        while db.scalar(select(Invite).where(Invite.code == code)) is not None:
            code = secrets.token_urlsafe(32)

        invite = Invite(code=code, email=normalized_email)
        db.add(invite)
        db.commit()

    print(f"{base_url.rstrip('/')}/register?code={code}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Management commands for Image Quality Improver.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    invite_parser = subparsers.add_parser("create-invite", help="Create a one-time registration invite.")
    invite_parser.add_argument("--email", help="Optionally restrict the invite to one email address.")
    invite_parser.add_argument(
        "--base-url",
        default=os.getenv("APP_BASE_URL", "http://localhost:7861"),
        help="Base URL used when printing the invite link.",
    )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.command == "create-invite":
        create_invite(email=args.email, base_url=args.base_url)


if __name__ == "__main__":
    main()
