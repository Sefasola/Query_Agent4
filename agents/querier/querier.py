import torch
import yaml
import json

from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.utils.quantization_config import BitsAndBytesConfig

from a2a.message import A2AMessage
from utils.config_loader import get_model_name
from utils.json_parser import parse_json



QUERIER_MODEL = get_model_name("querier")
device = "cuda" if torch.cuda.is_available() else "cpu"
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
)

model = AutoModelForCausalLM.from_pretrained(
    QUERIER_MODEL, 
    quantization_config=bnb_config
)
tokenizer = AutoTokenizer.from_pretrained(QUERIER_MODEL)

with open("prompts/querier_prompt.yaml", "r", encoding="utf-8") as file:
    prompt_data = yaml.safe_load(file)


def documents_to_text(doc_paths: list[str], max_pages: int | None = None) -> str:
    """
    PDF(ler)i sayfa sayfa okur ve etiketli bir metin blokuna dönüştürür.
    Her sayfa özel işaretlerle sarılır ki model sayfa bilgisini “görsün”.
    """
    import os
    try:
        import PyPDF2
    except Exception:
        PyPDF2 = None

    document_text_parts = []

    for di, path in enumerate(doc_paths, start=1):
        doc_name = os.path.basename(path)
        if path.lower().endswith(".pdf") and PyPDF2 is not None:
            with open(path, "rb") as fh:
                reader = PyPDF2.PdfReader(fh)
                num_pages = len(reader.pages)
                if max_pages is not None:
                    num_pages = min(num_pages, max_pages)

                for p in range(num_pages):
                    page = reader.pages[p]
                    text = page.extract_text() or ""
                    # Sayfa-etiketli blok
                    block = (
                        f"<|doc{di}({doc_name})_page_{p+1}_start|>\n"
                        f"{text}\n"
                        f"<|doc{di}_page_{p+1}_end|>\n"
                    )
                    document_text_parts.append(block)
        else:
            # PDF değilse (veya PyPDF2 yoksa) düz metin
            with open(path, "r", encoding="utf-8") as f:
                text = f.read()
            block = (
                f"<|doc{di}({doc_name})_page_1_start|>\n"
                f"{text}\n"
                f"<|doc{di}_page_1_end|>\n"
            )
            document_text_parts.append(block)

    return "\n".join(document_text_parts).strip()



def querier_process(docs: list[str], question: str, language: str = "Turkish", sender: str="querier-agent", receiver: str="coordinator"):
    """Generate a topic-focused summary in given language from given documents."""
    docs_text: str = documents_to_text(docs)

    instruction_prompt: str = prompt_data["instruction_prompt"]
    prompt: str = prompt_data["prompt"]
    output_json_format: str = json.loads(prompt_data["output_json_format"])

    filled_prompt = prompt.format(
        docs_text=docs_text,
        question=question,
        language=language
    )
    
    messages = [
        {"role": "system", "content": instruction_prompt},
        {"role": "user", "content": filled_prompt}
    ]
    
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer([text], return_tensors="pt").to(device)
    outputs = model.generate(inputs.input_ids, max_new_tokens=1024)
    
    response = tokenizer.batch_decode(outputs[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)[0]
    clean_response = response.replace("```json", "").replace("```", "").strip()

    try:
      full_data = json.loads(clean_response)
    except Exception:
      full_data = {}
    
    json_response: dict = parse_json(clean_response, output_json_format)
    answer: str = (json_response.get("answer") or "").strip()
    status: str = (json_response.get("status") or "").strip().upper()

    if status not in {"FOUND", "NOT_FOUND"}:
       status = "FOUND" if answer else "NOT_FOUND"

    
    support = []
    if isinstance(full_data, dict) and isinstance(full_data.get("support"), list):
      for s in full_data["support"]:
        if not isinstance(s, dict):
            continue
        doc = (str(s.get("doc", ""))).strip()
        try:
            page = int(s.get("page", 0))
        except Exception:
            page = 0
        quote = (str(s.get("quote", ""))).strip()
        support.append({"doc": doc, "page": page, "quote": quote})


    
    output = {"answer": answer, "status": status, "support": support}

    return A2AMessage(
        sender=sender,
        receiver=receiver,
        message_type="response",
        content=json.dumps(output, ensure_ascii=False),
        metadata={
            "model": QUERIER_MODEL, 
            "task": "qa_pdf",
            "content_type": "application/json"
        }
    )
