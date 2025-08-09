from airflow.www.fab_security.manager import AUTH_DB
from airflow.www.app import create_app
from flask_appbuilder.security.sqla.models import User
from flask_appbuilder.security.sqla.manager import SecurityManager

app = create_app()

with app.app_context():
    sm: SecurityManager = app.appbuilder.sm

    if not sm.find_user("nirnaya"):
        sm.add_user(
            username="nirnaya",
            first_name="nirnaya",
            last_name="khadka",
            email="nirnaya@example.com",
            role=sm.find_role("Admin"),
            password="nirnaya",
        )
        print("User created successfully")
    else:
        print("User already exists")
