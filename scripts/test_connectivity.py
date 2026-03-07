#!/usr/bin/env python3
"""
Diagnostic script to verify if SSL/connection issues are due to VPN or proxy.
Run: python scripts/test_connectivity.py
"""

import os
import ssl
import sys
from pathlib import Path

# Add project root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def check_proxy_env() -> dict[str, str | None]:
    """Check if proxy environment variables are set."""
    return {
        "HTTP_PROXY": os.environ.get("HTTP_PROXY"),
        "HTTPS_PROXY": os.environ.get("HTTPS_PROXY"),
        "http_proxy": os.environ.get("http_proxy"),
        "https_proxy": os.environ.get("https_proxy"),
        "NO_PROXY": os.environ.get("NO_PROXY"),
    }


def test_ssl_to_openai() -> tuple[bool, str]:
    """Test SSL connection to OpenAI's API host."""
    import socket

    host = "api.openai.com"
    port = 443

    try:
        context = ssl.create_default_context()
        with socket.create_connection((host, port), timeout=10) as sock:
            with context.wrap_socket(sock, server_hostname=host) as ssock:
                cert = ssock.getpeercert()
                return True, f"SSL OK. Cert issuer: {cert.get('issuer', 'N/A')}"
    except ssl.SSLCertVerificationError as e:
        return False, f"SSL verification failed: {e}"
    except ssl.SSLError as e:
        return False, f"SSL error: {e}"
    except socket.gaierror as e:
        return False, f"DNS/connection error: {e}"
    except Exception as e:
        return False, f"Unexpected: {type(e).__name__}: {e}"


def test_httpx_to_openai() -> tuple[bool, str]:
    """Test actual HTTPS request to OpenAI (like the embeddings call)."""
    try:
        import httpx

        # Simple GET to OpenAI's status/health - no auth needed for this test
        resp = httpx.get("https://api.openai.com/v1/models", timeout=15)
        # 401 is expected without key; we care about SSL/connection
        return True, f"HTTP request OK (status={resp.status_code})"
    except httpx.ConnectError as e:
        return False, f"ConnectError: {e}"
    except Exception as e:
        return False, f"{type(e).__name__}: {e}"


def test_openai_embeddings() -> tuple[bool, str]:
    """Test OpenAI embeddings (requires OPENAI_API_KEY in .env)."""
    from dotenv import load_dotenv

    load_dotenv(Path(__file__).resolve().parent.parent / ".env")
    key = os.environ.get("OPENAI_API_KEY")
    if not key:
        return False, "OPENAI_API_KEY not set in .env"

    try:
        from langchain_openai import OpenAIEmbeddings

        emb = OpenAIEmbeddings(model="text-embedding-3-small")
        emb.embed_query("test")
        return True, "Embeddings API call succeeded"
    except Exception as e:
        return False, f"{type(e).__name__}: {e}"


def main() -> None:
    print("=" * 60)
    print("Connectivity & SSL Diagnostic")
    print("=" * 60)

    # 1. Proxy check
    print("\n1. Proxy environment variables:")
    proxy_vars = check_proxy_env()
    has_proxy = False
    for k, v in proxy_vars.items():
        status = f"= {v}" if v else "(not set)"
        print(f"   {k} {status}")
        if v:
            has_proxy = True
    if has_proxy:
        print("   --> Proxy is configured. This can cause SSL issues with OpenAI.")
    else:
        print("   --> No proxy env vars set.")

    # 2. SSL socket test
    print("\n2. Raw SSL connection to api.openai.com:")
    ssl_ok, ssl_msg = test_ssl_to_openai()
    print(f"   {'PASS' if ssl_ok else 'FAIL'}: {ssl_msg}")

    # 3. HTTP client test
    print("\n3. HTTP request to api.openai.com (httpx):")
    http_ok, http_msg = test_httpx_to_openai()
    print(f"   {'PASS' if http_ok else 'FAIL'}: {http_msg}")

    # 4. Full embeddings test
    print("\n4. OpenAI embeddings (full pipeline):")
    emb_ok, emb_msg = test_openai_embeddings()
    print(f"   {'PASS' if emb_ok else 'FAIL'}: {emb_msg}")

    # Summary
    print("\n" + "=" * 60)
    if ssl_ok and not http_ok and ("SSL" in http_msg.upper() or "certificate" in http_msg.lower()):
        print("LIKELY CAUSE: Cert bundle mismatch (raw SSL works, httpx fails).")
        print("Your system trusts a corporate CA (e.g. Searce Forward Trust); httpx uses certifi.")
        print("Fix: Use system certs - run before pipeline:")
        print("     export SSL_CERT_FILE=/etc/ssl/cert.pem   # macOS Homebrew")
        print("     export REQUESTS_CA_BUNDLE=/etc/ssl/cert.pem")
    elif not ssl_ok:
        print("LIKELY CAUSE: VPN, corporate proxy, or SSL inspection.")
        print("Try: Disconnect VPN, or ask IT for the corporate CA cert.")
    elif has_proxy and not emb_ok:
        print("LIKELY CAUSE: Proxy intercepting HTTPS. Try unsetting HTTP_PROXY/HTTPS_PROXY.")
    elif not emb_ok:
        print("See individual test results above for details.")
    else:
        print("All tests passed. ETL pipeline should work.")
    print("=" * 60)


if __name__ == "__main__":
    main()
