from __future__ import annotations

import io
import os
import pickle
from pathlib import Path

from apiclient.http import MediaFileUpload, MediaIoBaseDownload
from google.auth.transport.requests import Request
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build
from tqdm import tqdm

# Define Google Drive API scope
SCOPES = ["https://www.googleapis.com/auth/drive"]


def save_files(service, items, output_folder):
    """Saves files from the provided items list to the specified output folder."""
    output_dir = Path(output_folder)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not items:
        print("No files found.")
    else:
        print("Downloading files:")
        for item in tqdm(items):
            if item["mimeType"] == "application/vnd.google-apps.folder":
                folder_path = output_dir / item["name"]
                folder_path.mkdir(exist_ok=True)
                listfolders(service, item["id"], str(folder_path))
            else:
                downloadfiles(
                    service, item["id"], item["name"], str(output_dir)
                )


def listfolders(service, folder_id, output_dir):
    """Recursively lists and downloads all files in a Google Drive folder and its subfolders."""
    page_token = None
    while True:
        results = (
            service.files()
            .list(
                pageSize=1000,
                q=f"'{folder_id}' in parents",
                fields="nextPageToken, files(id, name, mimeType)",
                pageToken=page_token,
            )
            .execute()
        )
        items = results.get("files", [])

        for item in items:
            if item["mimeType"] == "application/vnd.google-apps.folder":
                subfolder_path = os.path.join(output_dir, item["name"])
                os.makedirs(subfolder_path, exist_ok=True)
                listfolders(service, item["id"], subfolder_path)
            else:
                downloadfiles(service, item["id"], item["name"], output_dir)
                print(item["name"])

        page_token = results.get("nextPageToken")
        if not page_token:
            break


def downloadfiles(service, file_id, name, output_dir):
    """Downloads a single file from Google Drive to the specified output directory."""
    file_path = os.path.join(output_dir, name)
    if os.path.exists(file_path):
        print(f"File '{file_path}' already exists, skipping download.")
        return
    request = service.files().get_media(fileId=file_id)
    fh = io.BytesIO()
    downloader = MediaIoBaseDownload(fh, request)
    done = False
    while not done:
        status, done = downloader.next_chunk()
    with open(file_path, "wb") as f:
        fh.seek(0)
        f.write(fh.read())


def main(folder_id, output_folder):
    """Initializes Google Drive API, retrieves all files in the specified folder, and downloads them."""
    creds = None
    if os.path.exists("./data/auth/token.pickle"):
        with open("./data/auth/token.pickle", "rb") as token:
            creds = pickle.load(token)
    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        else:
            flow = InstalledAppFlow.from_client_secrets_file(
                "./data/auth/credentials.json", SCOPES
            )
            creds = flow.run_local_server()
        with open("./data/auth/token.pickle", "wb") as token:
            pickle.dump(creds, token)

    service = build("drive", "v3", credentials=creds)

    # Retrieve and download all items from the specified Google Drive folder
    page_token = None
    all_items = []
    while True:
        results = (
            service.files()
            .list(
                pageSize=1000,
                q=f"'{folder_id}' in parents",
                fields="nextPageToken, files(id, name, mimeType)",
                pageToken=page_token,
            )
            .execute()
        )

        items = results.get("files", [])
        all_items.extend(items)

        page_token = results.get("nextPageToken")
        if not page_token:
            break

    # Download all retrieved files to the specified output folder
    save_files(service, all_items, output_folder)


def upload_file(service, file_path, parent_folder_id=None):
    """Uploads a file to Google Drive."""
    file_metadata = {"name": os.path.basename(file_path)}
    if parent_folder_id:
        file_metadata["parents"] = [parent_folder_id]

    media = MediaFileUpload(file_path, resumable=True)
    file = (
        service.files()
        .create(body=file_metadata, media_body=media, fields="id")
        .execute()
    )
    print(f"Uploaded file '{file_path}' with ID: {file.get('id')}")


def upload_folder(service, folder_path, parent_folder_id=None):
    """Uploads a folder and its contents recursively to Google Drive."""
    folder_name = os.path.basename(folder_path)
    folder_metadata = {
        "name": folder_name,
        "mimeType": "application/vnd.google-apps.folder",
    }
    if parent_folder_id:
        folder_metadata["parents"] = [parent_folder_id]

    folder = service.files().create(body=folder_metadata, fields="id").execute()
    folder_id = folder.get("id")
    print(f"Created folder '{folder_name}' with ID: {folder_id}")

    for item in tqdm(os.listdir(folder_path)):
        item_path = os.path.join(folder_path, item)
        if os.path.isdir(item_path):
            upload_folder(service, item_path, folder_id)
        else:
            upload_file(service, item_path, folder_id)


def upload_main(upload_path, parent_folder_id=None):
    """Handles authentication and initiates upload."""
    creds = None
    if os.path.exists("./data/auth/token.pickle"):
        with open("./data/auth/token.pickle", "rb") as token:
            creds = pickle.load(token)
    if not creds or not creds.valid:
        # if creds and creds.expired and creds.refresh_token:
        #     creds.refresh(Request())
        # else:
        if True:
            flow = InstalledAppFlow.from_client_secrets_file(
                "./data/auth/credentials.json", SCOPES
            )
            creds = flow.run_local_server()
        with open("./data/auth/token.pickle", "wb") as token:
            pickle.dump(creds, token)

    service = build("drive", "v3", credentials=creds)

    if os.path.isdir(upload_path):
        upload_folder(service, upload_path, parent_folder_id)
    else:
        upload_file(service, upload_path, parent_folder_id)


if __name__ == "__main__":
    do_download = input(
        "Do you want to download files from Google Drive? (y/n): "
    )
    if do_download.lower() == "y":
        folder_id = input("Enter the Google Drive folder ID: ")
        output_folder = input("Enter the output directory path: ")
        main(folder_id, output_folder)
    elif do_download.lower() == "n":
        do_upload = input(
            "Do you want to upload files to Google Drive? (y/n): "
        )
        if do_upload.lower() == "y":
            upload_path = input("Enter the file/folder path to upload: ")
            parent_folder_id = input(
                "Enter the parent folder ID on Google Drive (leave blank for root): "
            )
            upload_main(
                upload_path, parent_folder_id if parent_folder_id else None
            )
        else:
            print("No action selected. Exiting...")
