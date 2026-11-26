from urllib.request import HTTPRedirectHandler


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def canonical_model(name: str) -> str:
    name = name.removeprefix("library/")
    return name if ":" in name.rsplit("/", 1)[-1] else name + ":latest"
