import time
import pandas as pd
from selenium import webdriver
from selenium.webdriver.common.by import By
import chromedriver_autoinstaller
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC

chromedriver_autoinstaller.install()
driver = webdriver.Chrome()
driver.maximize_window()

driver.execute_cdp_cmd('Network.setUserAgentOverride', {
    "userAgent": 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36'
})

driver.get("https://www.noxinfluencer.com/youtube/channel/UCa61MUMTPFo0AGWU1gylXtA")

time.sleep(2) #for login
username_field = driver.find_element(By.CSS_SELECTOR, "input[placeholder='Enter your account']")
password_field = driver.find_element(By.CSS_SELECTOR, "input[placeholder='Password']")
login_button = driver.find_element(By.CSS_SELECTOR, "div.auth-button.username")

username_field.send_keys("capsibista@gufum.com")  
password_field.send_keys("FILL") 
login_button.click()

print(f"{driver.current_url}")
print(f"{driver.title}")

time.sleep(5)#login sonrası sayfa yüklenmesi için

all_dropdowns = driver.find_elements(By.CSS_SELECTOR, "div.el-input.el-input--suffix input[placeholder='Select']")
dropdown = all_dropdowns[1] #ikinci dropdown
dropdown.click()

time.sleep(2) #dropdown yüklemesi için sleep

last_year_option = WebDriverWait(driver, 10).until(
    EC.element_to_be_clickable((By.XPATH, "//li[contains(@class, 'el-select-dropdown__item') and contains(., 'Last year')]"))
)
last_year_option.click()

list_view_icon = driver.find_element(By.CSS_SELECTOR, "i.kolicon.kol-icon-list-view")
list_view_icon.click()#text data formuna geçmek için

time.sleep(2)

data = []

previous_data = None 

while True:
    
    data_section = driver.find_element(By.CSS_SELECTOR, ".data-wrap")  
    driver.execute_script("arguments[0].scrollIntoView();", data_section)

    time.sleep(2)
    
    rows = driver.find_elements(By.CSS_SELECTOR, "tr.el-table__row")  
    print(f"data scraped: {len(rows)}")  

    if len(rows) == 0:
        print("no data found.")
    else:
        current_data = [] 
        for row in rows:
            try: 
                date = row.find_element(By.CSS_SELECTOR, "td.el-table__cell div.table-time").text.strip()
                total_followers = row.find_element(By.CSS_SELECTOR, "td.el-table__cell:nth-child(2) div.table-value").text.strip()
                total_views = row.find_element(By.CSS_SELECTOR, "td.el-table__cell:nth-child(3) div.table-value").text.strip()
                videos = row.find_element(By.CSS_SELECTOR, "td.el-table__cell:nth-child(4) div.table-value").text.strip()
                
                current_data.append({
                    "date": date,
                    "total_followers": total_followers,
                    "total_views": total_views,
                    "videos": videos
                })
            except Exception as e:
                print(f"error: {e}, row html: {row.get_attribute('outerHTML')}")  # Log row HTML

        if previous_data is not None and current_data == previous_data:
            print("now new data found, exiting.")
            break 

        previous_data = current_data
        data.extend(current_data)  

    try:
        next_button = driver.find_element(By.CSS_SELECTOR, "i.el-icon.el-icon-arrow-right")
        next_button.click()
        time.sleep(2)  
    except Exception as e:
        print("error clicking next button", e)
        break 

if data:
    df = pd.DataFrame(data)
    df.to_csv("C:/Users/Emre/Desktop/ML/csv_files/the_conscious_man.csv", index=False)
    print("\ndata saved.")
else:
    print("no data to extract")

driver.quit()
