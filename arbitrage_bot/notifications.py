import logging
import platform

logger = logging.getLogger(__name__)

try:
    from win10toast import ToastNotifier
    _toaster = ToastNotifier()
    NOTIFICATIONS_AVAILABLE = True
except ImportError:
    NOTIFICATIONS_AVAILABLE = False
    _toaster = None


def send_notification(title: str, message: str, duration: int = 10):
    """Cross-platform notification (Windows only for now)"""
    if NOTIFICATIONS_AVAILABLE and platform.system() == "Windows":
        try:
            _toaster.show_toast(title, message, duration=duration, threaded=True)
        except Exception as e:
            logger.debug(f"Notification failed: {e}")
    else:
        # Fallback: just log it
        logger.info(f"[NOTIFICATION] {title}: {message}")