
import os
from urllib.parse import urlparse

from playwright.sync_api import sync_playwright


IMAGE_DIR = "dataset/images"
TARGET_COUNT = 150

os.makedirs(IMAGE_DIR, exist_ok=True)


def collect_images():
    print("Starting human pose image collection...")

    with sync_playwright() as p:
        request = p.request.new_context(
            extra_http_headers={
                "User-Agent": "AugleAIInternProject/1.0"
            }
        )

        downloaded = 0
        continuation = {}

        while downloaded < TARGET_COUNT:
            params = {
                "action": "query",
                "format": "json",
                "list": "categorymembers",
                "cmtitle": "Category:Human_postures",
                "cmtype": "file",
                "cmlimit": "10",
            }

            params.update(continuation)

            response = request.get(
                "https://commons.wikimedia.org/w/api.php",
                params=params
            )
            print("API Status:",response.status)
            print("API Response:",response.text()[:1000])

            if not response.ok:
                print("Unable to access Wikimedia API")
                break

            data = response.json()

            files = data.get("query", {}).get("categorymembers", [])

            if not files:
                print("No more images found.")
                break

            for file_info in files:
                if downloaded >= TARGET_COUNT:
                    break

                image_title = file_info["title"]

                image_response = request.get(
                    "https://commons.wikimedia.org/w/api.php",
                    params={
                        "action": "query",
                        "format": "json",
                        "titles": image_title,
                        "prop": "imageinfo",
                        "iiprop": "url",
                    }
                )
                image_data = image_response.json()

                pages = image_data["query"]["pages"]

                image_url = None

                for page_info in pages.values():
                    image_info = page_info.get("imageinfo", [])
                    if image_info:
                        image_url = image_info[0]["url"]

                if not image_url:
                    continue

                extension = os.path.splitext(
                    urlparse(image_url).path
                )[1]

                if extension.lower() not in [
                    ".jpg", ".jpeg", ".png", ".webp"
                ]:
                    extension = ".jpg"

                filename = f"human_pose_{downloaded + 1}{extension}"
                file_path = os.path.join(IMAGE_DIR, filename)

                image_download = request.get(image_url)

                if image_download.ok:
                    with open(file_path, "wb") as image_file:
                        image_file.write(image_download.body())

                    downloaded += 1

                    print(
                        f"Downloaded {downloaded}/{TARGET_COUNT}: "
                        f"{filename}"
                    )

            continuation = data.get("continue", {})

            if not continuation:
                print("Wikimedia category finished.")
                break

        request.dispose()

    print(f"\nTotal images downloaded: {downloaded}")


if __name__ == "__main__":
    collect_images()
