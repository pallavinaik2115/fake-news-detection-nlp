
import re
import html

def clean_text(text):
    """
    Clean news article text before NLP processing.
    """

   
    if not isinstance(text, str):
        return ""

   
    text = html.unescape(text)

    
    text = text.lower()

    
    text = re.sub(r"http\S+|www\S+", "", text)

   
    text = re.sub(r"<[^>]+>", "", text)

   
    text = re.sub(r"[^a-zA-Z0-9\s']", " ", text)

    
    text = re.sub(r"\s+", " ", text).strip()

    return text
