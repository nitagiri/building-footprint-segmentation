
import requests
import time
from pathlib import Path
from html.parser import HTMLParser
from urllib.parse import urljoin, urlparse, unquote
from tqdm import tqdm

BASE_URL = (
    "https://www.cs.toronto.edu/"
    "~vmnih/data/mass_buildings/"
)

DATASET_DIR = Path("dataset")

SPLITS = {
    "train": "train",
    "val": "valid",
    "test": "test"
}

TYPES = {
    "images": "sat",
    "masks": "map"
}

EXTENSIONS = (
    ".tif", ".tiff", ".png", ".jpg", ".jpeg"
)

session = requests.Session()


class LinkParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links = []

    def handle_starttag(self, tag, attrs):
        if tag == "a":
            for key, value in attrs:
                if key == "href" and value:
                    self.links.append(value)


def get_image_links(index_url):
    response = session.get(index_url, timeout=60)
    response.raise_for_status()

    parser = LinkParser()
    parser.feed(response.text)

    links = []

    for link in parser.links:
        full_url = urljoin(index_url, link)
        path = urlparse(full_url).path

        if path.lower().endswith(EXTENSIONS):
            links.append(full_url)

    return sorted(set(links))


def download_file(url, destination):
    if destination.exists() and destination.stat().st_size > 0:
        return True

    temporary = destination.with_suffix(
        destination.suffix + ".part"
    )

    for attempt in range(3):
        try:
            with session.get(
                url, stream=True, timeout=120
            ) as response:

                response.raise_for_status()

                with open(temporary, "wb") as file:
                    for chunk in response.iter_content(
                        chunk_size=1024 * 1024
                    ):
                        if chunk:
                            file.write(chunk)

            if temporary.stat().st_size == 0:
                raise IOError("Empty downloaded file")

            temporary.replace(destination)
            return True

        except Exception as error:
            print(f"\nDownload attempt {attempt + 1} failed:")
            print(error)

            temporary.unlink(missing_ok=True)
            time.sleep(3)

    return False


def main():
    total_downloaded = 0
    failed = []

    for local_split, remote_split in SPLITS.items():
        for local_type, remote_type in TYPES.items():

            index_url = (
                f"{BASE_URL}{remote_split}/"
                f"{remote_type}/index.html"
            )

            destination_dir = (
                DATASET_DIR / local_split / local_type
            )

            destination_dir.mkdir(
                parents=True, exist_ok=True
            )

            print(f"\nProcessing {local_split}/{local_type}")

            links = get_image_links(index_url)

            print(f"Found {len(links)} files")

            for url in tqdm(links, unit="file"):
                filename = Path(
                    unquote(urlparse(url).path)
                ).name

                destination = destination_dir / filename

                if download_file(url, destination):
                    total_downloaded += 1
                else:
                    failed.append(url)

    print("\n" + "=" * 50)
    print("DATASET DOWNLOAD SUMMARY")
    print("=" * 50)

    for split in SPLITS:
        for data_type in TYPES:
            folder = DATASET_DIR / split / data_type

            files = [
                f for f in folder.iterdir()
                if f.suffix.lower() in EXTENSIONS
            ]

            print(f"{split}/{data_type}: {len(files)} files")

    print(f"\nSuccessful files: {total_downloaded}")
    print(f"Failed downloads: {len(failed)}")

    if failed:
        Path("failed_downloads.txt").write_text(
            "\n".join(failed)
        )
        print("Failed links saved to failed_downloads.txt")

    print("\nDownload process completed!")


if __name__ == "__main__":
    main()
