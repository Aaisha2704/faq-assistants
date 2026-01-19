from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas
faq_data = [
    ("Password incorrect", "Reset your password using the 'Forgot Password' option."),
    ("Account locked", "Contact IT support to unlock your account."),
    ("Unable to login", "Check your username and password, or reset credentials."),
    ("Slow internet", "Restart your router or contact your ISP."),
    ("Email not sending", "Verify SMTP settings or check your internet connection."),
    ("Application crash", "Update the app or reinstall it."),
    ("Printer not working", "Check connections, restart printer, or reinstall drivers."),
    ("File not opening", "Ensure correct application is installed, or repair the file."),
    ("System update failed", "Restart and retry, or free up disk space."),
    ("Cannot access shared drive", "Verify network connection and permissions."),
    ("Software license expired", "Renew your license or contact procurement."),
    ("VPN not connecting", "Check credentials and network settings."),
    ("Keyboard not responding", "Reconnect or replace the keyboard."),
    ("Mouse cursor frozen", "Reconnect or replace the mouse."),
    ("Blue screen error", "Restart and check for driver updates."),
    ("Mobile app not loading", "Clear cache or reinstall the app."),
    ("Website not opening", "Check internet connection or DNS settings."),
    ("Audio not working", "Check sound settings and drivers."),
    ("Camera not detected", "Enable permissions or reinstall drivers."),
    ("System overheating", "Clean vents and ensure proper cooling.")
]
c = canvas.Canvas("faq.pdf", pagesize=letter)
text = c.beginText(40, 750)
text.setFont("Helvetica", 12)

for q, a in faq_data:
    text.textLine(f"Problem: {q}")
    text.textLine(f"Answer: {a}")
    text.textLine("") 
c.drawText(text)
c.save()
print("faq.pdf created successfully with 20 FAQs!")
