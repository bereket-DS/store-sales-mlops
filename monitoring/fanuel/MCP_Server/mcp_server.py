import requests
from mcp.server import MCPServer

# Initialize the MCP Server
mcp = MCPServer("Store Sales Agent")


@mcp.tool()
def predict_sales(
        store_nbr: int,
        family: str,
        onpromotion: int,
        year: int = 2017,
        month: int = 8,
        day: int = 15,
        weekday: int = 1,
        recent_mean_4w: float = 4500.5,
        recent_mean_8w: float = 4400.0,
        recent_mean_12w: float = 4300.0,
        recent_mean_dow: float = 4600.2,
        is_holiday: int = 0
) -> dict:
    """
    Predicts the daily sales for a specific store and product family.
    Uses the FastAPI Docker container running locally.
    """
    url = "http://localhost:8000/predict"
    payload = {
        "store_nbr": store_nbr,
        "family": family,
        "onpromotion": onpromotion,
        "year": year,
        "month": month,
        "day": day,
        "weekday": weekday,
        "recent_mean_4w": recent_mean_4w,
        "recent_mean_8w": recent_mean_8w,
        "recent_mean_12w": recent_mean_12w,
        "recent_mean_dow": recent_mean_dow,
        "is_holiday": is_holiday
    }

    try:
        response = requests.post(url, json=payload)
        response.raise_for_status()
        return response.json()
    except Exception as e:
        return {"error": f"Failed to connect to the API. Is Docker running? Details: {str(e)}"}


if __name__ == "__main__":
    # Run the MCP server (for local agents)
    mcp.run()