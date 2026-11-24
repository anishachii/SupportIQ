
import json
from pathlib import Path

# Project knowledge base: sample articles written for SupportIQ.
# These are not verified historical support solutions.

articles = [
    {
        "id": "KB001",
        "title": "Connector Authentication Failure",
        "category": "connectors",
        "problem": "A data connector fails to authenticate or returns an invalid credentials error.",
        "solution": "Check that the API key, username, and password are correct. Verify that the credentials have not expired. Reconnect the integration using valid credentials and test the connection.",
        "source": "SupportIQ Sample Knowledge Base"
    },
    {
        "id": "KB002",
        "title": "Connector Synchronization Failure",
        "category": "connectors",
        "problem": "A connector stops synchronizing data or displays outdated information.",
        "solution": "Check the connector status and last synchronization time. Verify network connectivity and API permissions. Restart synchronization and inspect error logs for failed requests.",
        "source": "SupportIQ Sample Knowledge Base"
    },
    {
        "id": "KB003",
        "title": "Missing Data in Connector",
        "category": "connectors",
        "problem": "Some records are missing after importing data through a connector.",
        "solution": "Check synchronization filters, date ranges, API permissions, and pagination settings. Run a manual synchronization and compare the imported records with the source system.",
        "source": "SupportIQ Sample Knowledge Base"
    },
    {
        "id": "KB004",
        "title": "Dashboard Not Loading",
        "category": "dashboards",
        "problem": "A dashboard remains blank, loads slowly, or displays a loading error.",
        "solution": "Refresh the dashboard and check the browser connection. Verify that the user has permission to access the dashboard. If the issue continues, inspect the dashboard data sources and application logs.",
        "source": "SupportIQ Sample Knowledge Base"
    },
    {
        "id": "KB005",
        "title": "Dashboard Displays Incorrect Data",
        "category": "dashboards",
        "problem": "Dashboard charts show unexpected or outdated values.",
        "solution": "Check the selected date range, dashboard filters, and data refresh time. Verify the underlying data source and compare the chart values with the source records.",
        "source": "SupportIQ Sample Knowledge Base"
    },
    {
        "id": "KB006",
        "title": "Dashboard Access Denied",
        "category": "dashboards",
        "problem": "A user receives an access denied message when opening a dashboard.",
        "solution": "Verify the user's workspace membership and assigned permissions. Ask an administrator to grant the appropriate dashboard access if necessary.",
        "source": "SupportIQ Sample Knowledge Base"
    },
    {
        "id": "KB007",
        "title": "Alert Not Triggering",
        "category": "alerts",
        "problem": "An alert does not trigger when its expected condition occurs.",
        "solution": "Review the alert condition, threshold, evaluation frequency, and data source. Confirm that the monitored metric contains recent data and that the alert is enabled.",
        "source": "SupportIQ Sample Knowledge Base"
    },
    {
        "id": "KB008",
        "title": "Duplicate Alert Notifications",
        "category": "alerts",
        "problem": "Users receive repeated or duplicate notifications for the same alert.",
        "solution": "Check whether multiple alert rules monitor the same condition. Review notification frequency and deduplication settings. Disable redundant rules where appropriate.",
        "source": "SupportIQ Sample Knowledge Base"
    },
    {
        "id": "KB009",
        "title": "Alert Notification Delivery Failure",
        "category": "alerts",
        "problem": "An alert is triggered but its notification is not delivered.",
        "solution": "Verify the notification channel configuration, recipient address, and delivery permissions. Check notification logs and test the configured channel.",
        "source": "SupportIQ Sample Knowledge Base"
    },
    {
        "id": "KB010",
        "title": "Report Generation Failure",
        "category": "reports",
        "problem": "A report fails to generate or returns an error.",
        "solution": "Check the report filters, selected date range, and data source availability. Verify that the user has permission to generate the report. Retry after correcting invalid parameters.",
        "source": "SupportIQ Sample Knowledge Base"
    },
    {
        "id": "KB011",
        "title": "Report Export Problem",
        "category": "reports",
        "problem": "A report cannot be downloaded or exported.",
        "solution": "Check the export format and file size. Verify browser download permissions and available storage. Try exporting the report again using a supported format.",
        "source": "SupportIQ Sample Knowledge Base"
    },
    {
        "id": "KB012",
        "title": "Billing Invoice Discrepancy",
        "category": "billing",
        "problem": "A customer notices an unexpected charge or an incorrect invoice amount.",
        "solution": "Review the invoice period, subscription plan, usage records, and applicable taxes. Compare the invoice with the billing history. Escalate unresolved discrepancies to the billing team.",
        "source": "SupportIQ Sample Knowledge Base"
    },
    {
        "id": "KB013",
        "title": "Subscription Plan Change",
        "category": "billing",
        "problem": "A user cannot change or upgrade their subscription plan.",
        "solution": "Verify the account's billing permissions and current subscription status. Check whether the requested plan is available. If the change remains blocked, contact the billing team.",
        "source": "SupportIQ Sample Knowledge Base"
    },
    {
        "id": "KB014",
        "title": "Workspace User Access Problem",
        "category": "users_workspace",
        "problem": "A user cannot access a workspace or sees a permission error.",
        "solution": "Verify the user's account status, workspace membership, and assigned role. Ask a workspace administrator to review permissions and resend an invitation if needed.",
        "source": "SupportIQ Sample Knowledge Base"
    },
    {
        "id": "KB015",
        "title": "User Invitation Not Received",
        "category": "users_workspace",
        "problem": "A new workspace member does not receive an invitation email.",
        "solution": "Confirm that the email address is correct. Ask the user to check spam and junk folders. Verify that the invitation was sent successfully and resend it if necessary.",
        "source": "SupportIQ Sample Knowledge Base"
    }
]

output_path = Path("knowledge_base/sample_articles.json")
output_path.parent.mkdir(parents=True, exist_ok=True)

with open(output_path, "w", encoding="utf-8") as file:
    json.dump(articles, file, indent=4, ensure_ascii=False)

print(f"Knowledge base created: {output_path}")
print(f"Number of articles: {len(articles)}")
print("Categories:", sorted(set(a["category"] for a in articles)))
