from icrawler.builtin import BingImageCrawler

def scrape_shirt_images(color, max_num=50):
    save_dir = f"data/raw/shirts/{color}"
    crawler = BingImageCrawler(storage={'root_dir': save_dir})
    query = f"person wearing {color} shirt"
    
    crawler.crawl(keyword=query, max_num=max_num, min_size=(200, 200), file_idx_offset=0)
    print(f"✅ Downloaded {max_num} {color} shirt images to {save_dir}")

# Run for different colors
for clr in ['white']:
    scrape_shirt_images(clr, max_num=50)
