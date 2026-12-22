"""Private Supabase Storage using authenticated reads and TUS uploads."""

import base64
import re
from urllib.parse import urljoin, urlsplit

import httpx


class Supabase:
    def __init__(self, location, key):
        project, bucket = location.split("/", 1)
        if not re.fullmatch("[a-z0-9]{8,64}", project) or not key:
            raise ValueError("Enter the project reference, bucket and Supabase access token")
        self.base = f"https://{project}.storage.supabase.co/storage/v1"
        self.headers = {"Authorization": "Bearer " + key, "apikey": key}
        self.bucket = bucket
        self.http = httpx.Client(headers=self.headers, timeout=120, trust_env=False)
        result = self.http.get(f"{self.base}/bucket/{bucket}")
        result.raise_for_status()
        if result.json().get("public") is not False:
            raise ValueError("FIT requires a private bucket")

    def url(self, name):
        return f"{self.base}/object/authenticated/{self.bucket}/{name}"

    def exists(self, name):
        with self.http.stream("GET", self.url(name), headers={"Range": "bytes=0-0"}) as response:
            if response.status_code == 404 or (
                response.status_code == 400 and b"not found" in response.read().lower()
            ):
                return False
            response.raise_for_status()
            return True

    def read(self, name, path):
        with self.http.stream("GET", self.url(name)) as response:
            response.raise_for_status()
            with path.open("wb") as f:
                for chunk in response.iter_bytes(1024**2):
                    f.write(chunk)

    def put(self, name, path, create):
        meta = {
            "bucketName": self.bucket,
            "objectName": name,
            "contentType": "application/octet-stream",
        }
        header = ",".join(k + " " + base64.b64encode(v.encode()).decode() for k, v in meta.items())
        url = self.base + "/upload/resumable"
        response = self.http.post(
            url,
            headers={
                "Tus-Resumable": "1.0.0",
                "Upload-Length": str(path.stat().st_size),
                "Upload-Metadata": header,
                "x-upsert": "false" if create else "true",
            },
        )
        response.raise_for_status()
        target = urljoin(url, response.headers["Location"])
        if urlsplit(target).netloc != urlsplit(url).netloc or urlsplit(target).scheme != "https":
            raise ValueError("Unexpected upload destination")
        with path.open("rb") as f:
            while chunk := f.read(6 * 1024**2):
                r = self.http.patch(
                    target,
                    content=chunk,
                    headers={
                        "Tus-Resumable": "1.0.0",
                        "Content-Type": "application/offset+octet-stream",
                        "Upload-Offset": str(f.tell() - len(chunk)),
                    },
                )
                r.raise_for_status()
                if int(r.headers["Upload-Offset"]) != f.tell():
                    raise ValueError("Wrong upload offset")
