"""The Telegram bot: send it a message and it shows its Boolean reasoning.

    python bot.py

Needs TELEGRAM_BOT_TOKEN, either in the environment or in a .env file next to
this script (see .env.example). Get a token from @BotFather in Telegram.

In a private chat the bot explains every message step by step. In a group it
stays quiet unless a message is classified as spam (for this the bot's privacy
mode must be turned off in @BotFather: /setprivacy -> Disable). /check, sent as
a reply to any message, always gives the full explanation.
"""

from __future__ import annotations

import logging
import os

from telegram import BotCommand, Update
from telegram.constants import ChatType
from telegram.ext import Application, CommandHandler, ContextTypes, MessageHandler, filters

import explain

log = logging.getLogger("boolean-bot")


async def start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await update.effective_message.reply_html(explain.INTRO)


async def rule(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await update.effective_message.reply_html(explain.format_truth_table())


async def stats(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await update.effective_message.reply_html(explain.format_stats())


async def try_these(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await update.effective_message.reply_html(explain.format_try())


async def check(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """/check as a reply to a message, or /check <text>."""
    message = update.effective_message
    target = message.reply_to_message
    if target is not None:
        text = target.text or target.caption or ""
    else:
        parts = (message.text or "").split(maxsplit=1)
        text = parts[1] if len(parts) > 1 else ""
    if not text:
        await message.reply_text("Reply /check to a text message, or send /check followed by some text.")
        return
    await message.reply_html(explain.format_analysis(text))


async def classify(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    message = update.effective_message
    spam = explain.is_spam(message.text)
    log.info("chat type %s: verdict %s", update.effective_chat.type, "spam" if spam else "ham")
    if update.effective_chat.type == ChatType.PRIVATE:
        await message.reply_html(explain.format_analysis(message.text))
    elif spam:
        await message.reply_html(explain.format_group_warning(message.text))


async def set_menu(app: Application) -> None:
    """Fill Telegram's "/" menu with the bot's commands when it starts."""
    await app.bot.set_my_commands([BotCommand(name, about) for name, about in explain.COMMANDS])


def build_app(token: str) -> Application:
    app = Application.builder().token(token).post_init(set_menu).build()
    app.add_handler(CommandHandler(["start", "help"], start))
    app.add_handler(CommandHandler("rule", rule))
    app.add_handler(CommandHandler("stats", stats))
    app.add_handler(CommandHandler("try", try_these))
    app.add_handler(CommandHandler("check", check))
    app.add_handler(MessageHandler(filters.UpdateType.MESSAGE & filters.TEXT & ~filters.COMMAND, classify))
    return app


def main() -> None:
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass

    token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    if not token:
        raise SystemExit("Set TELEGRAM_BOT_TOKEN (copy .env.example to .env and paste your token from @BotFather).")

    logging.basicConfig(format="%(asctime)s %(levelname)s %(name)s: %(message)s", level=logging.INFO)
    # httpx logs every request URL at INFO level, and those URLs contain the bot token.
    logging.getLogger("httpx").setLevel(logging.WARNING)

    log.info("Bot is running. Press Ctrl+C to stop.")
    build_app(token).run_polling(allowed_updates=Update.ALL_TYPES)


if __name__ == "__main__":
    main()
