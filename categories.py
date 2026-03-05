import pandas as pd
import re

CATEGORY_MAP = {

    # ---------------- FOOD ----------------
    "food": [
        "wok hey", "wokhey",
        "koufu",
        "noodle stall",
        "85 redhill",
        "pontian",
        "gyg", "mexican food corp"          # guzman y gomez 
        "kfc",
        "lenu",
        "leshrimp",
        "shake shack",
        "don don donki",
        "pastago",
        "mcdonald", "mcdonald's", "mcdonalds",
        "waffles",
        "tongue tip",
        "astons",
        "andes",
        "yat ka yan",
        "carl's jr", "carls jr",
        "lauwang",
        "yoshinoya",
        "kopitiam",
        "creamy duck",
    ],

    # ---------------- DRINKS / BUBBLE TEA / COFFEE ----------------
    "drinks": [
        "koi",
        "playmade",
        "luckin coffee",
        "chicha",
        "hollin",
        "liho",
        "juice farm",
        "beutea",
        "wingstop",
        "canopy",             # food canopy / canopy coffee
    ],

    # ---------------- GROCERIES ----------------
    "groceries": [
        "fairprice", "fp xtra"
        "cold storage", "cs fresh"
        "giant",
        "sheng siong",
    ],

    # ---------------- TRANSPORT ----------------
    "transport": [
        "bus/mrt",
        "grab",
        "comfort",
        "gojek",
        "transit"
    ],

    # ---------------- ENTERTAINMENT / LEISURE ----------------
    "entertainment": [
        "aspire cuesports",
        "cathay",
        "cinema",
        "superbowl",
    ],

    # ---------------- RETAIL / SHOPPING ----------------
    "retail": [
        "uniqlo",
        "daiso",
        "shein",
        "shopee",
        "taobao",
        "steam purchase",
        "evergreen",        # evergreen stationery
        "watsons",
    ],

    # ---------------- FINTECH / PAYMENT PROCESSORS ----------------
    "fintech": [
        "fomo pay",
        "2c2*",
        "nets",
    ],

    # ---------------- CASH / BANK ----------------
    "cash": [
        "cash rebate",
        "one debit card cash rebate",
        "atm",
    ],

    # ---------------- MISCELLANEOUS ----------------
    "miscellaneous": [
        "clipper", "clippers",    # haircuts
    ],
}


# Inverted index: keyword → category (built once at import time)
_KEYWORD_INDEX: dict[str, str] = {
  kw: cat
  for cat, keywords in CATEGORY_MAP.items()
  for kw in keywords
}

# catch merchants from SP
_SP_PATTERN = re.compile(r'\bsp\d*\b', re.IGNORECASE)  # matches "SP", "SP6", "SP12A" etc

def categorise_merchant(row: pd.Series) -> str:
  """
  Returns the category for a merchant name using substring keyword matching.
  Matching is case-insensitive. First match wins.
  PayNow rows are short-circuited by direction before keyword matching.
  Returns "uncategorised" if no keyword matches.
  """
  merchant = row["merchant"]
  payment_mode = row["payment_mode"]
  is_outgoing = row["is_outgoing"]

  if not isinstance(merchant, str):
    return "transfer_out" if is_outgoing else "transfer_in"
  
    # word-boundary SP check before keyword index
  if _SP_PATTERN.search(merchant.lower()):
    return "food"

  for keyword, category in _KEYWORD_INDEX.items():
    if keyword in merchant.lower():
      return category

  # no keyword matched — if PayNow, it's a person transfer; otherwise uncategorised
  if payment_mode == "PAYNOW-FAST":
    return "transfer_out" if is_outgoing else "transfer_in"

  return "uncategorised"

def categorise_series(df: pd.DataFrame) -> pd.Series:
  return df.apply(categorise_merchant, axis=1)