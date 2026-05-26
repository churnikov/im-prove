from datetime import datetime, timezone
from html import escape

from fastapi import APIRouter, Depends, Form, Query, Request, status
from fastapi.responses import HTMLResponse, RedirectResponse
from sqlalchemy import select
from sqlalchemy.orm import Session

from image_quality_api.database import SessionLocal, get_db
from image_quality_api.models import Invite, User
from image_quality_api.security import (
    SESSION_COOKIE_NAME,
    create_session_token,
    hash_password,
    verify_password,
    verify_session_token,
)


router = APIRouter()


def normalize_email(email: str) -> str:
    return email.strip().lower()


def get_current_user(request: Request, db: Session = Depends(get_db)) -> User | None:
    user_id = verify_session_token(request.cookies.get(SESSION_COOKIE_NAME))
    if user_id is None:
        return None
    return db.get(User, user_id)


def get_gradio_user(request: Request) -> str | None:
    user_id = verify_session_token(request.cookies.get(SESSION_COOKIE_NAME))
    if user_id is None:
        return None
    with SessionLocal() as db:
        user = db.get(User, user_id)
        return user.email if user else None


def auth_page(
    title: str,
    action: str,
    button: str,
    error: str | None = None,
    invite_code: str | None = None,
) -> HTMLResponse:
    error_html = f'<p class="error">{escape(error)}</p>' if error else ""
    invite_input = (
        f'<input name="invite_code" type="hidden" value="{escape(invite_code)}">'
        if invite_code
        else ""
    )
    alternate = (
        ""
        if action == "/login"
        else '<p>Already have an account? <a href="/login">Log in</a></p>'
    )
    return HTMLResponse(
        f"""
        <!doctype html>
        <html>
          <head>
            <title>{escape(title)}</title>
            <style>
              body {{
                font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
                margin: 0;
                min-height: 100vh;
                display: grid;
                place-items: center;
                background: #f6f7f9;
                color: #171717;
              }}
              main {{
                width: min(92vw, 380px);
                padding: 28px;
                background: white;
                border: 1px solid #e6e8eb;
                border-radius: 8px;
                box-shadow: 0 16px 40px rgba(0, 0, 0, 0.08);
              }}
              h1 {{ margin: 0 0 20px; font-size: 24px; }}
              label {{ display: block; margin: 14px 0 6px; font-weight: 600; }}
              input {{
                width: 100%;
                box-sizing: border-box;
                padding: 10px 12px;
                border: 1px solid #cfd5dd;
                border-radius: 6px;
                font-size: 16px;
              }}
              button {{
                width: 100%;
                margin-top: 20px;
                padding: 11px 14px;
                border: 0;
                border-radius: 6px;
                background: #171717;
                color: white;
                font-size: 16px;
                font-weight: 700;
                cursor: pointer;
              }}
              a {{ color: #155eef; }}
              .error {{ color: #b42318; margin: 0 0 14px; }}
            </style>
          </head>
          <body>
            <main>
              <h1>{escape(title)}</h1>
              {error_html}
              <form method="post" action="{escape(action)}">
                {invite_input}
                <label for="email">Email</label>
                <input id="email" name="email" type="email" required autocomplete="email">
                <label for="password">Password</label>
                <input id="password" name="password" type="password" required autocomplete="current-password">
                <button type="submit">{escape(button)}</button>
              </form>
              {alternate}
            </main>
          </body>
        </html>
        """
    )


@router.get("/", response_class=HTMLResponse)
def home(user: User | None = Depends(get_current_user)):
    return RedirectResponse("/studio" if user else "/login")


@router.get("/login", response_class=HTMLResponse)
def login_form() -> HTMLResponse:
    return auth_page("Log in", "/login", "Log in")


@router.post("/login", response_model=None)
def login(
    email: str = Form(...),
    password: str = Form(...),
    db: Session = Depends(get_db),
):
    user = db.scalar(select(User).where(User.email == normalize_email(email)))
    if user is None or not verify_password(password, user.password_hash):
        return auth_page("Log in", "/login", "Log in", "Invalid email or password.")

    response = RedirectResponse("/studio", status_code=status.HTTP_303_SEE_OTHER)
    response.set_cookie(
        SESSION_COOKIE_NAME,
        create_session_token(user.id),
        httponly=True,
        samesite="lax",
    )
    return response


@router.get("/register", response_class=HTMLResponse)
def register_form(
    code: str | None = Query(default=None),
    db: Session = Depends(get_db),
):
    invite = get_valid_invite(db, code)
    if invite is None:
        return RedirectResponse("/login", status_code=status.HTTP_303_SEE_OTHER)
    return auth_page("Create account", "/register", "Create account", invite_code=invite.code)


@router.post("/register", response_model=None)
def register(
    email: str = Form(...),
    password: str = Form(...),
    invite_code: str = Form(...),
    db: Session = Depends(get_db),
):
    normalized_email = normalize_email(email)
    invite = get_valid_invite(db, invite_code)
    if invite is None:
        return RedirectResponse("/login", status_code=status.HTTP_303_SEE_OTHER)
    if invite.email is not None and normalize_email(invite.email) != normalized_email:
        return auth_page(
            "Create account",
            "/register",
            "Create account",
            "This invite was issued for a different email address.",
            invite_code=invite.code,
        )
    if len(password) < 8:
        return auth_page(
            "Create account",
            "/register",
            "Create account",
            "Password must be at least 8 characters.",
            invite_code=invite.code,
        )
    if db.scalar(select(User).where(User.email == normalized_email)) is not None:
        return auth_page(
            "Create account",
            "/register",
            "Create account",
            "An account with this email already exists.",
            invite_code=invite.code,
        )

    user = User(email=normalized_email, password_hash=hash_password(password))
    db.add(user)
    db.flush()
    invite.used_at = datetime.now(timezone.utc)
    invite.used_by_user_id = user.id
    db.commit()
    db.refresh(user)

    response = RedirectResponse("/studio", status_code=status.HTTP_303_SEE_OTHER)
    response.set_cookie(
        SESSION_COOKIE_NAME,
        create_session_token(user.id),
        httponly=True,
        samesite="lax",
    )
    return response


@router.post("/logout")
def logout():
    response = RedirectResponse("/login", status_code=status.HTTP_303_SEE_OTHER)
    response.delete_cookie(SESSION_COOKIE_NAME)
    return response


@router.get("/api/me")
def me(user: User | None = Depends(get_current_user)) -> dict[str, str | int | None]:
    if user is None:
        return {"id": None, "email": None}
    return {"id": user.id, "email": user.email}


def get_valid_invite(db: Session, code: str | None) -> Invite | None:
    if not code:
        return None
    return db.scalar(
        select(Invite).where(
            Invite.code == code.strip(),
            Invite.used_at.is_(None),
        )
    )
