from langchain_core.tools import tool

from tools.date_tool import convert_date_to_gregorian


@tool
def convert_date_to_gregorian_tool(value: str) -> str:
    """
    Convert a Persian/Jalali date to Gregorian YYYY-MM-DD format.
    """
    return convert_date_to_gregorian(value)


DATE_TOOLS = [
    convert_date_to_gregorian_tool,
]
