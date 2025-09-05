@echo off
REM Stop on error
setlocal enabledelayedexpansion

echo Creating virtual environment...
python -m venv venv

echo Activating virtual environment...
call .\venv\Scripts\activate

echo Upgrading pip...
python -m pip install --upgrade pip

echo Installing dependencies...
pip install -r requirements.txt

echo =====================================
echo Setup complete.
echo To activate the environment later run:
echo     venv\Scripts\activate
echo To deactivate the virtual environment run:
echo     deactivate
echo To run the program run:
echo     python src/main.py
echo =====================================
