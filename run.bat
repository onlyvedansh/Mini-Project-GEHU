@echo off

python manage.py makemigrations market_app
python manage.py migrate
python manage.py runserver
pause
