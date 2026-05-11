import database

print("Testing database...")
print("\n1. Checking users:")
conn = database.get_db_connection()
cursor = conn.cursor()
cursor.execute("SELECT username, full_name FROM users")
users = cursor.fetchall()
if users:
    for user in users:
        print(f"   - {user['username']} ({user['full_name']})")
else:
    print("   NO USERS FOUND!")
conn.close()

print("\n2. Testing authentication:")
user = database.authenticate_user('john.doe', 'password123')
if user:
    print(f"   ✅ SUCCESS: {user['full_name']}")
else:
    print("   ❌ FAILED: Invalid credentials")

print("\nDone.")
