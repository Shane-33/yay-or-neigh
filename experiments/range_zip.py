"""Open a public ZIP over HTTP ranges without downloading the entire benchmark."""

import argparse
import io
import re
from zipfile import ZipFile

import requests


class RemoteZip(io.RawIOBase):
    def __init__(self, url):
        self.url = url
        self.session = requests.Session()
        self.offset = 0
        self.cache_start = 0
        self.cache = b''
        with self.session.get(url, headers={'Range': 'bytes=0-0'}, stream=True, timeout=30) as probe:
            header = re.fullmatch(r'bytes 0-0/(\d+)', probe.headers.get('Content-Range', ''))
            if probe.status_code != 206 or header is None:
                raise OSError(f'Archive server did not support byte ranges ({probe.status_code})')
            self.length = int(header[1])

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.offset

    def seek(self, offset, whence=0):
        self.offset = (0, self.offset, self.length)[whence] + offset
        if self.offset < 0:
            raise OSError('Negative ZIP offset')
        return self.offset

    def read(self, size=-1):
        start = self.offset
        end = self.length if size < 0 else min(self.length, start + size)
        if end <= start:
            return b''
        if not (self.cache_start <= start and end <= self.cache_start + len(self.cache)):
            stop = min(self.length, max(end, start + 131072))
            headers = {'Range': f'bytes={start}-{stop - 1}', 'Accept-Encoding': 'identity'}
            response = self.session.get(self.url, headers=headers, stream=True, timeout=60)
            with response:
                if response.status_code != 206 or response.headers.get('Content-Range') != f'bytes {start}-{stop - 1}/{self.length}':
                    raise OSError(f'Unexpected archive range ({response.status_code})')
                self.cache = response.content
            if len(self.cache) != stop - start:
                raise OSError('Incomplete range response')
            self.cache_start = start
        self.offset = end
        return self.cache[start - self.cache_start:end - self.cache_start]

    def close(self):
        self.session.close()
        super().close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('url')
    args = parser.parse_args()
    with RemoteZip(args.url) as source, ZipFile(source) as archive:
        for item in archive.infolist():
            print(item.filename)
