import requests
from bs4 import BeautifulSoup
import pandas as pd
import time
from datetime import datetime
import os

class CarbonDataCrawler:
    def __init__(self):
        self.base_urls = {
            'shanghai': 'https://www.cneeex.com/',  # 上海环境能源交易所
            'guangdong': 'https://cnemission.com/',  # 广州碳排放权交易所
            'chongqing': 'http://www.tanjiaoyi.com/tanshichang/',  # 重庆碳排放权交易中心
            'hubei': 'http://www.hbets.cn/'  # 湖北碳排放权交易中心
        }
        self.data_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data')
        if not os.path.exists(self.data_dir):
            os.makedirs(self.data_dir)
    
    def crawl_shanghai(self):
        """爬取上海碳交易数据"""
        try:
            url = self.base_urls['shanghai']
            response = requests.get(url, timeout=10)
            response.raise_for_status()
            
            # 这里需要根据实际网页结构进行解析
            # 由于网页结构可能会变化，这里提供一个示例实现
            soup = BeautifulSoup(response.text, 'html.parser')
            
            # 示例：假设数据在表格中
            table = soup.find('table', class_='data-table')
            if table:
                rows = table.find_all('tr')
                data = []
                for row in rows[1:]:  # 跳过表头
                    cols = row.find_all('td')
                    if len(cols) >= 4:
                        date = cols[0].text.strip()
                        price = cols[1].text.strip()
                        volume = cols[2].text.strip()
                        amount = cols[3].text.strip()
                        data.append([date, price, volume, amount])
                
                if data:
                    df = pd.DataFrame(data, columns=['date', 'price', 'volume', 'amount'])
                    df['date'] = pd.to_datetime(df['date'])
                    df['price'] = pd.to_numeric(df['price'])
                    df['volume'] = pd.to_numeric(df['volume'])
                    df['amount'] = pd.to_numeric(df['amount'])
                    df = df.sort_values('date')
                    
                    file_path = os.path.join(self.data_dir, 'shanghai_carbon.csv')
                    df.to_csv(file_path, index=False)
                    print(f"上海碳交易数据已保存到 {file_path}")
                    return df
        except Exception as e:
            print(f"爬取上海数据失败: {e}")
        return None
    
    def crawl_guangdong(self):
        """爬取广东碳交易数据"""
        try:
            url = self.base_urls['guangdong']
            response = requests.get(url, timeout=10)
            response.raise_for_status()
            
            # 这里需要根据实际网页结构进行解析
            soup = BeautifulSoup(response.text, 'html.parser')
            
            # 示例实现
            table = soup.find('table', class_='carbon-price-table')
            if table:
                rows = table.find_all('tr')
                data = []
                for row in rows[1:]:
                    cols = row.find_all('td')
                    if len(cols) >= 4:
                        date = cols[0].text.strip()
                        price = cols[1].text.strip()
                        volume = cols[2].text.strip()
                        amount = cols[3].text.strip()
                        data.append([date, price, volume, amount])
                
                if data:
                    df = pd.DataFrame(data, columns=['date', 'price', 'volume', 'amount'])
                    df['date'] = pd.to_datetime(df['date'])
                    df['price'] = pd.to_numeric(df['price'])
                    df['volume'] = pd.to_numeric(df['volume'])
                    df['amount'] = pd.to_numeric(df['amount'])
                    df = df.sort_values('date')
                    
                    file_path = os.path.join(self.data_dir, 'guangdong_carbon.csv')
                    df.to_csv(file_path, index=False)
                    print(f"广东碳交易数据已保存到 {file_path}")
                    return df
        except Exception as e:
            print(f"爬取广东数据失败: {e}")
        return None
    
    def crawl_chongqing(self):
        """爬取重庆碳交易数据"""
        try:
            url = self.base_urls['chongqing']
            response = requests.get(url, timeout=10)
            response.raise_for_status()
            
            # 这里需要根据实际网页结构进行解析
            soup = BeautifulSoup(response.text, 'html.parser')
            
            # 示例实现
            table = soup.find('table', class_='cq-carbon-table')
            if table:
                rows = table.find_all('tr')
                data = []
                for row in rows[1:]:
                    cols = row.find_all('td')
                    if len(cols) >= 4:
                        date = cols[0].text.strip()
                        price = cols[1].text.strip()
                        volume = cols[2].text.strip()
                        amount = cols[3].text.strip()
                        data.append([date, price, volume, amount])
                
                if data:
                    df = pd.DataFrame(data, columns=['date', 'price', 'volume', 'amount'])
                    df['date'] = pd.to_datetime(df['date'])
                    df['price'] = pd.to_numeric(df['price'])
                    df['volume'] = pd.to_numeric(df['volume'])
                    df['amount'] = pd.to_numeric(df['amount'])
                    df = df.sort_values('date')
                    
                    file_path = os.path.join(self.data_dir, 'chongqing_carbon.csv')
                    df.to_csv(file_path, index=False)
                    print(f"重庆碳交易数据已保存到 {file_path}")
                    return df
        except Exception as e:
            print(f"爬取重庆数据失败: {e}")
        return None
    
    def crawl_hubei(self):
        """爬取湖北碳交易数据"""
        try:
            url = self.base_urls['hubei']
            response = requests.get(url, timeout=10)
            response.raise_for_status()
            
            # 这里需要根据实际网页结构进行解析
            soup = BeautifulSoup(response.text, 'html.parser')
            
            # 示例实现
            table = soup.find('table', class_='hubei-carbon-table')
            if table:
                rows = table.find_all('tr')
                data = []
                for row in rows[1:]:
                    cols = row.find_all('td')
                    if len(cols) >= 4:
                        date = cols[0].text.strip()
                        price = cols[1].text.strip()
                        volume = cols[2].text.strip()
                        amount = cols[3].text.strip()
                        data.append([date, price, volume, amount])
                
                if data:
                    df = pd.DataFrame(data, columns=['date', 'price', 'volume', 'amount'])
                    df['date'] = pd.to_datetime(df['date'])
                    df['price'] = pd.to_numeric(df['price'])
                    df['volume'] = pd.to_numeric(df['volume'])
                    df['amount'] = pd.to_numeric(df['amount'])
                    df = df.sort_values('date')
                    
                    file_path = os.path.join(self.data_dir, 'hubei_carbon.csv')
                    df.to_csv(file_path, index=False)
                    print(f"湖北碳交易数据已保存到 {file_path}")
                    return df
        except Exception as e:
            print(f"爬取湖北数据失败: {e}")
        return None
    
    def crawl_all(self):
        """爬取所有城市的碳交易数据"""
        print("开始爬取碳交易数据...")
        
        # 爬取各个城市的数据
        shanghai_df = self.crawl_shanghai()
        time.sleep(2)  # 避免请求过于频繁
        
        guangdong_df = self.crawl_guangdong()
        time.sleep(2)
        
        chongqing_df = self.crawl_chongqing()
        time.sleep(2)
        
        hubei_df = self.crawl_hubei()
        
        # 合并数据
        if all([shanghai_df is not None, guangdong_df is not None, chongqing_df is not None, hubei_df is not None]):
            # 重命名列，确保一致性
            shanghai_df = shanghai_df.rename(columns={'price': 'shanghai_price', 'volume': 'shanghai_volume', 'amount': 'shanghai_amount'})
            guangdong_df = guangdong_df.rename(columns={'price': 'guangdong_price', 'volume': 'guangdong_volume', 'amount': 'guangdong_amount'})
            chongqing_df = chongqing_df.rename(columns={'price': 'chongqing_price', 'volume': 'chongqing_volume', 'amount': 'chongqing_amount'})
            hubei_df = hubei_df.rename(columns={'price': 'hubei_price', 'volume': 'hubei_volume', 'amount': 'hubei_amount'})
            
            # 合并数据
            merged_df = shanghai_df.merge(guangdong_df, on='date', how='outer')
            merged_df = merged_df.merge(chongqing_df, on='date', how='outer')
            merged_df = merged_df.merge(hubei_df, on='date', how='outer')
            
            # 按日期排序
            merged_df = merged_df.sort_values('date')
            
            # 保存合并后的数据
            merged_file_path = os.path.join(self.data_dir, 'carbon_all.csv')
            merged_df.to_csv(merged_file_path, index=False)
            print(f"合并后的碳交易数据已保存到 {merged_file_path}")
            return merged_df
        else:
            print("部分城市数据爬取失败，无法生成合并数据")
            return None

if __name__ == '__main__':
    crawler = CarbonDataCrawler()
    crawler.crawl_all()
