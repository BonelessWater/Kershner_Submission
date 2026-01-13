from playwright.sync_api import sync_playwright
import json
import pandas as pd
import time

def scrape_with_100y_data():
    """
    Scrape TradingEconomics with full 100 years of data.
    Automatically clicks the 100y button to load all historical data.
    """
    
    with sync_playwright() as p:
        print("🚀 Launching browser...")
        browser = p.chromium.launch(headless=False)  # Set to True to hide browser
        page = browser.new_page()
        
        print("🔍 Loading page...")
        page.goto("https://tradingeconomics.com/united-states/building-permits", 
                  wait_until='domcontentloaded')
        
        # Wait for the chart to appear
        print("⏳ Waiting for chart to load...")
        page.wait_for_timeout(10000) # need to manually change the website to get all the data
        
        # Look for and click the 100y button
        print("🔘 Looking for 100y button...")
        
        # Try multiple selectors for the 100y button
        button_selectors = [
            "text=100y",
            "text=100Y",
            "a:has-text('100y')",
            "button:has-text('100y')",
            "[data-range='100y']",
            ".range-selector:has-text('100y')",
            "a[href*='100y']",
        ]
        
        clicked = False
        for selector in button_selectors:
            try:
                button = page.locator(selector).first
                if button.is_visible(timeout=1000):
                    print(f"✅ Found 100y button with selector: {selector}")
                    button.click()
                    clicked = True
                    print("🔘 Clicked 100y button!")
                    break
            except:
                continue
        
        if not clicked:
            print("⚠️  Could not find 100y button, trying JavaScript approach...")
            
            # Try to trigger it via JavaScript
            page.evaluate("""
                () => {
                    // Look for elements with text "100y"
                    const elements = Array.from(document.querySelectorAll('a, button, span'));
                    const button = elements.find(el => el.textContent.trim() === '100y' || el.textContent.trim() === '100Y');
                    if (button) {
                        button.click();
                        return true;
                    }
                    
                    // Try to find and trigger the range change directly
                    if (typeof changeRange === 'function') {
                        changeRange('100y');
                        return true;
                    }
                    
                    return false;
                }
            """)
            print("🔘 Attempted to click via JavaScript")
        
        # Wait for the chart to reload with new data
        print("⏳ Waiting for chart to reload with 100y data...")
        page.wait_for_timeout(5000)  # Give it 5 seconds to reload
        
        # Extract the chart data
        print("\n📊 Extracting chart data...")
        
        chart_data = page.evaluate("""
            () => {
                // Method 1: Highcharts
                if (typeof Highcharts !== 'undefined' && Highcharts.charts) {
                    for (let chart of Highcharts.charts) {
                        if (chart && chart.series && chart.series.length > 0) {
                            const data = chart.series[0].data.map(point => ({
                                date: new Date(point.x).toISOString().split('T')[0],
                                value: point.y
                            }));
                            return { success: true, data: data, source: 'Highcharts' };
                        }
                    }
                }
                
                // Method 2: Look for global data variables
                if (typeof window.chartData !== 'undefined') {
                    return { success: true, data: window.chartData, source: 'window.chartData' };
                }
                
                // Method 3: Check for te_data or similar
                const globalVars = Object.keys(window).filter(key => 
                    key.includes('data') || key.includes('chart') || key.includes('series')
                );
                
                for (let varName of globalVars) {
                    const value = window[varName];
                    if (Array.isArray(value) && value.length > 100) {
                        return { success: true, data: value, source: varName };
                    }
                }
                
                return { success: false, message: 'No data found' };
            }
        """)
        
        browser.close()
        
        # Process results
        if chart_data and chart_data.get('success'):
            data = chart_data['data']
            source = chart_data.get('source', 'unknown')
            
            print(f"✅ Extracted {len(data)} data points from {source}!")
            print(f"📅 Date range: {data[0]['date'] if 'date' in data[0] else 'N/A'} to {data[-1]['date'] if 'date' in data[-1] else 'N/A'}")
            
            # Convert to DataFrame
            df = pd.DataFrame(data)
            
            print(f"\n📋 DataFrame shape: {df.shape}")
            print(f"📋 Columns: {list(df.columns)}")
            print(f"\n📊 First 10 rows:")
            print(df.head(10))
            
            if len(df) > 10:
                print(f"\n📊 Last 10 rows:")
                print(df.tail(10))
            
            # Save
            df.to_csv("building_permits_100y.csv", index=False)
            print(f"\n💾 Saved {len(df)} rows to building_permits_100y.csv")
            
            # Also save as JSON for backup
            df.to_json("building_permits_100y.json", orient='records', indent=2)
            print(f"💾 Also saved to building_permits_100y.json")
            
            return df
        else:
            print("❌ Failed to extract data")
            print(f"   Response: {chart_data}")
            return None

if __name__ == "__main__":
    try:
        scrape_with_100y_data()
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()