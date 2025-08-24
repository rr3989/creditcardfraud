import numpy as np
import pandas as pd
import pickle
import joblib
from flask import Flask, render_template, redirect, request, jsonify, url_for, session, flash
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE
from flask_sqlalchemy import SQLAlchemy
from flask_login import LoginManager, UserMixin, login_user, logout_user, login_required, current_user
from werkzeug.security import generate_password_hash, check_password_hash
import sqlite3
import os
from werkzeug.utils import secure_filename


app= Flask(__name__)
app.secret_key="creditcardfraud"


# Register Users route
@app.route('/register', methods=["GET", "POST"])
def register():
    if request.method == "POST":
        username = request.form.get("username")
        password = request.form.get("password")
        role = request.form.get("role")

        if not username or not password or not role:
            return render_template("sign_up.html", error="Values not entered!")
        hashed_password = generate_password_hash(password)
        with sqlite3.connect("database.db") as conn:
            cursor = conn.cursor()
            cursor.execute('''
                   CREATE TABLE IF NOT EXISTS USERS (
                       id INTEGER PRIMARY KEY AUTOINCREMENT,
                       name TEXT NOT NULL UNIQUE,
                       password TEXT NOT NULL,
                       role TEXT NOT NULL
                   );
               ''')
            conn.commit()  # Commit the table creation

        cursor.execute("SELECT name FROM USERS WHERE name = ?", (username,))
        existing_user = cursor.fetchone()

        if existing_user:
            return render_template("sign_up.html", error="Username already Exists!")
        else:
            # Insert the new user
            cursor.execute("INSERT INTO USERS (name, password, role) VALUES (?, ?, ?)",
                           (username, hashed_password, role))
            conn.commit() # Commit the transaction
            return redirect(url_for("login"))

    return render_template("sign_up.html")

# Login route
@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        username = request.form.get("username")
        password_entered = request.form.get("password")

        with sqlite3.connect("database.db") as conn:
            conn.row_factory = sqlite3.Row
            cursor = conn.cursor()
            cursor.execute("SELECT id, name, password, role FROM USERS WHERE name = ?", (username,))
            user = cursor.fetchone()

            if user:
                username = user['name']
                role = user['role']
                stored_hashed_password = user['password']  # Access by column name thanks to row_factory
                if check_password_hash(stored_hashed_password, password_entered):
                    session['username'] = username  # Store the username in the session
                    session['logged_in'] = True  # A flag to indicate logged-in status
                    session['user_role'] = role  # Store other user info if needed
                    if role =='admin':
                        return redirect(url_for("admin", username=username))
                    else:
                        return redirect(url_for("dashboard",username=username))
                else:
                    return render_template("login.html", error="Invalid username or password")
            else:
                return render_template("login.html", error="Invalid username or password")
    return render_template("login.html")


#Show Users List
@app.route("/users", methods=["POST","GET"])
def users():
    if 'logged_in' not in session or not session['logged_in']:
        return redirect(url_for("login"))
    else:
        connect = sqlite3.connect('database.db')
        cursor = connect.cursor()
        cursor.execute('SELECT * FROM USERS')
        data = cursor.fetchall()
        return render_template("users.html", data=data)

    return render_template("dashboard.html")

#Route for Delete Users
@app.route("/deleteusers", methods=["POST","GET"])
def deleteusers():
    selected_user_ids = request.form.getlist('selected_users')
    with sqlite3.connect("database.db") as conn:
        cursor = conn.cursor()
        int_ids = [int(uid) for uid in selected_user_ids if uid.isdigit()]
        print(f"DEBUG: Parsed integer IDs for deletion: {int_ids}")
        placeholders = ','.join('?' * len(int_ids))
        delete_query = f"DELETE FROM USERS WHERE id IN ({placeholders})"
        print(f"DEBUG: Executing SQL: '{delete_query}' with parameters: {tuple(int_ids)}")
        cursor.execute(delete_query, tuple(int_ids))
        conn.commit()
        rows_deleted = cursor.rowcount
        print(f"DEBUG: Successfully deleted {rows_deleted} row(s).")

    return redirect(url_for("admin"))

#Route for Main User Dashboard
@app.route("/dashboard")
def dashboard():
    if 'logged_in' not in session or not session['logged_in']:
        return redirect(url_for("login"))
    return render_template("dashboard.html", username=session.get('username'), role=session.get('user_role'))

#Route for Main User Dashboard
@app.route("/admin")
def admin():
    if 'logged_in' not in session or not session['logged_in']:
        return redirect(url_for("login"))
    return render_template("admin.html", username=session.get('username'), role=session.get('user_role'))

# API route
@app.route("/predict_api")
def predict_api():
    return render_template("Predict_API_Client.html")

# Logout route
@app.route("/logout")
def logout():
    session.clear()
    return render_template("login.html")

#Route for Index or Home File
@app.route("/")
def home():
    return render_template("index.html")

#Route for Predicting Individual Transactions
@app.route("/predict", methods=["POST","GET"])
def predict():
    #Fraud
    # form_array=np.array([[0,1,1.023873869,	2.001485266,	-4.769751832,	3.819194585,	-1.271754227,	-1.734662427,	-3.059245032,	0.889804792,	0.415382113,	-3.955812344,	3.572054816,	-7.186451591,	0.147242341,	-5.249304549,	1.678333674,	-2.641473109,	-1.31205856,	-0.391716051,	1.118263552,	0.204137684,	0.343282649,	-0.054195664,	0.709653952,	-0.372215867,	-2.032068366,	0.366777602,	0.395170669,	0.020205539,1]])
    #form_array=np.array([[-1.813280485, 4.917850711, -5.926129694, 5.701500431, 1.204392572, -3.035137548, -1.713402063, 0.561257391, -3.796354252, -7.454840651, 7.388055123, -10.47522865, -0.379314527, -11.73672912, -2.086988952, -2.442353983, -3.535523512, 0.130360307, -2.071450488, 0.576656033, 0.615641835, -0.406427275, -0.737018076, -0.279641772, 1.106766374, 0.323885478, 0.894766672, 0.5695186, 1]])
    #form_array=np.array([[-1.813280485, 4.917850711, -5.926129694, 5.701500431, 1.204392572, -3.035137548, -1.713402063, 0.561257391, -3.796354252, -7.454840651, 7.388055123, -10.47522865, -0.379314527, -11.73672912, -2.086988952, -2.442353983, -3.535523512, 0.130360307, -2.071450488, 0.576656033, 0.615641835, -0.406427275, -0.737018076, -0.279641772, 1.106766374, 0.323885478, 0.894766672, 0.5695186, 1]])
    #Normal
    #form_array=np.array([[-1.158233093, 0.877736755, 1.548717847, 0.403033934, -0.407193377, 0.095921462, 0.592940745, -0.270532677, 0.817739308, 0.753074432, -0.822842878, 0.53819555, 1.345851593, -1.119669835, 0.17512113, -0.451449183, -0.237033239, -0.038194787, 0.803486925, 0.40854236, -0.009430697, 0.798278495, -0.13745808, 0.141266984, -0.206009588, 0.502292224, 0.21942223, 0.215153147, 69.99]])
    cc_details=(request.form['cc'])
    token = cc_details.split(",")
    ccdetailtoken=np.array([round(float(i),4) for i in token])
    form_array=np.array([ccdetailtoken])
    model=joblib.load(open("..\\model\\credit_card_fraud_detect_model.pkl","rb"))
    prediction = model.predict(form_array)[0]
    if prediction == 0:
       result = "Normal Transaction"
    else:
        result = "Fraud Transaction"
    return render_template("result.html",result=result)

#Route for Building Model
@app.route("/buildmodel", methods=["POST","GET"])
def buildmodel():
    data = pd.read_csv("creditcard.csv")
    sc = StandardScaler()
    data['Amount'] = sc.fit_transform(pd.DataFrame(data['Amount']))
    data.drop_duplicates()
    X = data.drop('Class', axis=1)
    y = data['Class']
    X_res, y_res = SMOTE().fit_resample(X, y)
    X_train, X_test, y_train, y_test = train_test_split(X_res, y_res, test_size = 0.2, random_state = 42)
    clf = DecisionTreeClassifier()
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)
    dtc = DecisionTreeClassifier()
    dtc.fit(X_res, y_res)
    joblib.dump(dtc, "..\\model\\credit_card_fraud_detect_model.pkl")
    return render_template("build.html")

#Route for File Prediction
@app.route('/filepredict', methods=['GET', 'POST'])
def filepredict():
    if request.method == 'POST':
        # upload file flask
        f = request.files.get('file')
        # Extracting uploaded file name
        data_filename = secure_filename(f.filename)
        # read csv
        uploaded_df = pd.read_csv(data_filename,encoding='unicode_escape')
        form_array = uploaded_df.to_numpy()
        model = joblib.load(open("..\\model\\credit_card_fraud_detect_model.pkl", "rb"))
        predictions = []  # To store all predictions
        for i in range(len(form_array)):
            single_transaction_data = form_array[i]
            single_transaction_data_reshaped = single_transaction_data.reshape(1, -1)
            prediction = model.predict(single_transaction_data_reshaped)
            if prediction == 0:
                result = "Normal Transaction"
                print("Normal Transaction")
            else:
                result = "Fraud Transaction"
                print("Fraud Transaction")
            predictions.append(result)

        uploaded_df['Fraud_Prediction'] = predictions
        df_to_display = uploaded_df[['TransactionID', 'Fraud_Prediction']]
        prediction_records = df_to_display.to_dict(orient='records')

        return render_template("result.html", prediction=prediction_records)


@app.route("/api/predict", methods=["POST"])
def predict_transaction():

    model = joblib.load(open("..\\model\\credit_card_fraud_detect_model.pkl", "rb"))
    # Ensure the request content type is JSON
    data = request.get_json()
    transaction_data_raw = data["transaction_data"]

    # Convert list to numpy array and reshape for single sample prediction
    # The model expects a 2D array: [[feature1, feature2, ...]]
    single_transaction_data = np.array(transaction_data_raw).reshape(1, -1)
    prediction_result = model.predict(single_transaction_data)

    if prediction_result[0] == 0:
        result_message = "Normal Transaction"
    else:
        result_message = "Fraud Transaction"

    # Return the prediction result as JSON
    return jsonify({
        "prediction": result_message,
        "raw_prediction": int(prediction_result[0]) # Convert numpy int to standard int
    }), 200


if __name__ == "__main__":
    app.run()

