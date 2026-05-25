@echo off
:: 1. 初始化 Anaconda 环境路径 (请确保路径指向你的 anaconda3 安装位置)
call D:\hujingrun\anaconda3\Scripts\activate.bat D:\hujingrun\anaconda3\envs\cv_rag

:: 2. 启动 Streamlit
streamlit run app.py

pause