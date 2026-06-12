"""Optional browser-based Cloudflare cookie capture.

Everything in this subpackage requires the ``[browser]`` extra
(``pip install "deepseek4free[browser] @ git+https://..."``) and a real browser
on the host. It is deliberately isolated from the request path: the core client
never imports it. Use it to *produce* a ``cookies.json`` / ``DEEPSEEK_COOKIES``
value, then inject that into the client via a cookie provider.
"""

from .browsers import find_browser_path

__all__ = ["find_browser_path"]
