#for load
from langchain_core.documents import Document
import pymupdf   # PyMuPDF
#for clean
import re
from collections import Counter
#for metadata
from datetime import datetime, timezone
#for chunking
from langchain_text_splitters import RecursiveCharacterTextSplitter
#searching 
