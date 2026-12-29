import os

# Tests never open a real window or touch the real Windows taskbar.
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
