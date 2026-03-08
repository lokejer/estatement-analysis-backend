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
        "gyg", "mexican food corp",          # guzman y gomez 
        "kfc",
        "lenu",
        "leshrimp", "le shrimp",
        "shake shack",
        "don don donki",
        "pastago",
        "mcdonald", "mcdonald's", "mcdonalds",
        "tongue tip",
        "astons",
        "andes",
        "yat ka yan",
        "carl's jr", "carls jr",
        "lauwang", "lau wang",
        "yoshinoya",
        "yakiniku",
        "hangawi food",
        "potato corner",
        "burger king",
        "kopitiam",
        "wingstop",
        "sbcd",
        "ichikokudo",
        "nam kee",
        "battercatch",
        "chix hot",
        "bhc chicken",
        "shi li fang",
        "seng kee",
        "japanese fo",
        "sang nila",
        "scarlett",
        "hainanese c",
        "long john silver",
        "syed cafe",
        "monster planet",
        "tori-q",
        "subway",
        "khin kee",
        "yong tau",
        "fu hua soya",       # dessert
        "waffles", "creamy duck",       # SP6 waffles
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
        "ijooz",
        "coca-cola",
        "beverages",
        "canopy",             # food canopy / canopy coffee
    ],

    # ---------------- GROCERIES ----------------
    "groceries": [
        "fairprice", "fp xtra",
        "cold storage", "cs fresh",
        "giant",
        "sheng siong",
    ],

    # ---------------- TRANSPORT ----------------
    "transport": [
        "bus/mrt",
        "grab",
        "comfort",
        "gojek",
        "transit",
        "ryde",
        "anywheel",     # bicycle rental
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
        "decathlon",
        "hm sg",            # H&M
        "apple.com",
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
        "UOB",
        "one debit card cash rebate",
        "atm",
    ],

    # ---------------- MISCELLANEOUS ----------------
    "miscellaneous": [
        "clipper", "clippers",    # haircuts
        "7 eleven"
    ],
}


# Inverted index: keyword → category (built once at import time)
_KEYWORD_INDEX: dict[str, str] = {
  kw: cat
  for cat, keywords in CATEGORY_MAP.items()
  for kw in keywords
}

_SP_PATTERN = re.compile(r'\bsp\d*\b', re.IGNORECASE)  # matches "SP", "SP6", "SP12A" etc

###
# The decision tree for PayNow with no keyword match:
# 
# PAYNOW OTHR → transfer_in        (proven: always incoming person)
# PIB         → transfer_out       (outgoing, keyword already had chance to catch merchants)
# MBK         → transfer_out       (outgoing, same reasoning as PIB)
# unknown     → direction fallback (defensive, shouldn't occur in clean data)
###

def categorise_merchant(row: pd.Series) -> str:
  merchant = row["merchant"]
  payment_mode = row["payment_mode"]
  is_outgoing = row["is_outgoing"]
  paynow_mode = row["paynow_mode"]

  if not isinstance(merchant, str): # protect against rows with missing merchant (NaN)
    return "transfer_out" if is_outgoing else "transfer_in"

  # short-circuit for "month-start balance" rows
  if payment_mode == "BALANCE B/F":
    return "balance"

  # attempt word-boundary check for "SP" before keyword matching
  if _SP_PATTERN.search(merchant.lower()):
    return "food"

  # attempt keyword match → applies to all payment modes including PayNow
  for keyword, category in _KEYWORD_INDEX.items():
    if keyword in merchant.lower():
      return category

  # no keyword matched — resolve using paynow_mode
  if payment_mode == "PAYNOW-FAST":
    if paynow_mode == "PAYNOW OTHR":
      return "transfer_in"        # always incoming, always a person
    if paynow_mode in ("PIB", "MBK"):
      return "transfer_out"       # outgoing, no keyword match → person
    
    # paynow_mode is null/unknown → fall back to direction
    return "transfer_out" if is_outgoing else "transfer_in"

  return "uncategorised"

def categorise_series(df: pd.DataFrame) -> pd.Series:
  return df.apply(categorise_merchant, axis=1)