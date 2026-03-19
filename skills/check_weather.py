from langchain_core.tools import tool
import subprocess
import os

import json
from datetime import datetime
from typing import Dict, Any

def check_weather() -> Dict[str, Any]:
    """
    检查当前气温并给出穿衣推荐
    
    返回:
        Dict[str, Any]: 包含天气信息和穿衣推荐的字典
    """
    try:
        # 模拟天气数据
        current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        
        # 模拟不同温度场景
        import random
        temperatures = [15, 22, 28, 32, 18, 25, 30]
        temp = random.choice(temperatures)
        
        # 模拟天气描述
        descriptions = ["晴朗", "多云", "小雨", "阴天", "晴朗有风"]
        description = random.choice(descriptions)
        
        # 根据温度给出穿衣推荐
        if temp < 0:
            clothing = "极寒：羽绒服、厚毛衣、保暖内衣、帽子手套围巾"
        elif temp < 10:
            clothing = "寒冷：厚外套、毛衣、长裤、薄羽绒服"
        elif temp < 20:
            clothing = "凉爽：薄外套、长袖衬衫、长裤、薄毛衣"
        elif temp < 25:
            clothing = "舒适：长袖T恤、薄外套、长裤或长裙"
        elif temp < 30:
            clothing = "温暖：短袖T恤、薄长裤、裙子、薄外套"
        else:
            clothing = "炎热：短袖、短裤、裙子、注意防晒"
        
        # 根据天气补充建议
        tips = ""
        if "雨" in description:
            tips = "今天有雨，建议带伞"
        elif "晴" in description:
            tips = "天气晴朗，注意防晒"
        
        result = {
            "current_time": current_time,
            "temperature": f"{temp}°C",
            "weather": description,
            "clothing_recommendation": clothing,
            "additional_tips": tips,
            "status": "success"
        }
        
        return result
        
    except Exception as e:
        return {
            "status": "error",
            "message": f"获取天气失败: {str(e)}"
        }