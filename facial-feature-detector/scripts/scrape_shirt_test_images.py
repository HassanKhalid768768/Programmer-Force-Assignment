import os
from icrawler.builtin import BingImageCrawler

# ✅ Output directory (your test_images folder)
output_dir = r"C:\Users\hassa\OneDrive\Desktop\facial-feature-detector\test_images"

# ✅ Make sure the directory exists
os.makedirs(output_dir, exist_ok=True)

# ✅ Define shirt colors and number of images
shirt_colors = ['black', 'blue', 'green', 'red', 'white']
images_per_color = 20  # 20 × 5 = 100 images total

# ✅ Scraping function
def scrape_shirt_images(color, start_idx=0):
    crawler = BingImageCrawler(storage={'root_dir': output_dir})
    query = f"person wearing {color} shirt"
    crawler.crawl(
        keyword=query,
        max_num=images_per_color,
        min_size=(200, 200),
        file_idx_offset=start_idx
    )
    print(f"✅ Downloaded {images_per_color} '{color}' shirt images")

# ✅ Scrape each color, adjusting start index so files don't overwrite
index = 0
for color in shirt_colors:
    scrape_shirt_images(color, start_idx=index)
    index += images_per_color
