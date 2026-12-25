import io

import pytest

from scripts import download_flash_vision as vision

URL = "https://example.test/shard"
FILE = bytes(range(256))


class Response(io.BytesIO):
    def __init__(self, data, status, content_range=None):
        super().__init__(data)
        self.status = status
        self.headers = {"Content-Range": content_range} if content_range else {}


def serve(monkeypatch, respond):
    def urlopen(req, timeout):
        start, end = map(int, req.get_header("Range").removeprefix("bytes=").split("-"))
        return respond(start, end)

    monkeypatch.setattr(vision.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(vision.time, "sleep", lambda _: None)


def test_ranges_are_read_and_resumed(monkeypatch):
    # The server ends every response after 10 bytes.
    def respond(start, end):
        end = min(end, start + 9)
        return Response(FILE[start:end + 1], 206, f"bytes {start}-{end}/256")

    serve(monkeypatch, respond)
    assert vision.fetch_bytes(URL, 5, 12) == FILE[5:13]
    assert vision.RangeStream(URL, 20, 60).read_exact(40) == FILE[20:60]


def test_failed_reconnects_are_retried(monkeypatch):
    opens = 0

    def respond(start, end):
        nonlocal opens
        opens += 1
        if opens in (2, 3):  # the network is gone for a while after the first response ends early
            raise vision.urllib.error.URLError("no network")
        return Response(FILE[start:start + 10] if opens == 1 else FILE[start:end + 1], 206, f"bytes {start}-{end}/256")

    serve(monkeypatch, respond)
    out = io.BytesIO()
    vision.RangeStream(URL, 20, 60).stream_to_file(out, 40)
    assert out.getvalue() == FILE[20:60]
    assert opens == 4


@pytest.mark.parametrize("respond", [
    lambda start, end: Response(FILE, 200),
    lambda start, end: Response(FILE[:end - start + 1], 200),
    lambda start, end: Response(FILE[:end - start + 1], 206, f"bytes 0-{end - start}/256"),
    lambda start, end: Response(FILE[start:end + 1], 206),
])
def test_other_bytes_than_asked_for_are_refused(monkeypatch, respond):
    serve(monkeypatch, respond)
    with pytest.raises(OSError, match="asked for bytes 20-59"):
        vision.fetch_bytes(URL, 20, 59)
    with pytest.raises(OSError, match="asked for bytes 20-59"):
        vision.RangeStream(URL, 20, 60).read_exact(40)
    with pytest.raises(OSError, match="asked for bytes 20-59"):
        vision.RangeStream(URL, 20, 60).stream_to_file(io.BytesIO(), 40)
