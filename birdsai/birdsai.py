import requests
import zipfile
import os

def download_birdsai(url, filename):
    headers = {'User-Agent': 'Mozilla/5.0'}
    print(f"Downloading {filename}...")
    
    with requests.get(url, stream=True, headers=headers) as r:
        r.raise_for_status() # This will stop the script if the link is dead
        with open(filename, "wb") as f:
            for chunk in r.iter_content(chunk_size=1024*1024): # 1MB chunks
                f.write(chunk)
                
    print(f"Extracting {filename}...")
    try:
        with zipfile.ZipFile(filename, 'r') as zip_ref:
            zip_ref.extractall("D:/NETRA/birdsai/")
        print(f"Done: {filename}")
        os.remove(filename)
    except zipfile.BadZipFile:
        print(f"Error: {filename} is corrupt or not a zip. Check your internet or disk space.")

# Direct individual zip links
urls = {
    "Real.zip": "https://lilawildlife.blob.core.windows.net",
    "Simulation.zip": "https://lilawildlife.blob.core.windows.net"
}

for name, url in urls.items():
    download_birdsai(url, name)
