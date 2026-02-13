import csv
import json
import sys
from pathlib import Path
from typing import Dict, List

ROOT_DIR = Path(__file__).resolve().parent
SRC_DIR = ROOT_DIR / "Project" / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from generator import OllamaConnectionError, generate_messages
from ingestion import parse_profile
from memory import retrieve_similar
from persona import build_persona


def _print_menu() -> None:
    print("\nLLM Outreach System")
    print("1. Generate from single profile")
    print("2. Batch process CSV")
    print("3. Query memory for similar profiles")
    print("0. Exit")



def _read_multiline_input(prompt: str) -> str:
    print(prompt)
    print("Paste text and press Enter on an empty line to finish.")
    lines: List[str] = []
    while True:
        line = input()
        if line.strip() == "":
            break
        lines.append(line)
    return "\n".join(lines).strip()



def _display_messages(messages: Dict[str, str]) -> None:
    for channel, content in messages.items():
        print(f"\n[{channel.upper()}]")
        print(content)



def _process_profile_text(profile_text: str) -> Dict:
    parsed = parse_profile(profile_text)
    persona = build_persona(parsed)
    messages = generate_messages(persona)

    print("\nPersona Summary:")
    print(persona.get("persona_summary", "N/A"))
    _display_messages(messages)

    return {
        "profile_text": profile_text,
        "persona": persona,
        "messages": messages,
    }



def _generate_from_single_profile() -> None:
    profile_text = _read_multiline_input("\nEnter a single profile:")
    if not profile_text:
        print("No profile text provided.")
        return

    try:
        _process_profile_text(profile_text)
    except OllamaConnectionError as exc:
        print(f"Generation failed: {exc}")



def _extract_profile_text_from_row(row: Dict[str, str], fallback_fields: List[str]) -> str:
    for field in fallback_fields:
        value = row.get(field)
        if value and value.strip():
            return value.strip()

    combined = " ".join((value or "").strip() for value in row.values() if value)
    return combined.strip()



def _batch_process_csv() -> None:
    csv_path_raw = input("\nEnter CSV path: ").strip().strip('"')
    if not csv_path_raw:
        print("CSV path is required.")
        return

    csv_path = Path(csv_path_raw)
    if not csv_path.exists():
        print(f"CSV not found: {csv_path}")
        return

    output_path = csv_path.with_name(f"{csv_path.stem}_outreach_output.csv")
    preferred_fields = ["profile_text", "profile", "text", "bio", "description"]

    processed_count = 0
    success_count = 0

    with csv_path.open("r", encoding="utf-8-sig", newline="") as infile, output_path.open(
        "w", encoding="utf-8", newline=""
    ) as outfile:
        reader = csv.DictReader(infile)
        if not reader.fieldnames:
            print("CSV must include a header row.")
            return

        writer = csv.DictWriter(
            outfile,
            fieldnames=[
                "row_number",
                "profile_text",
                "persona_summary",
                "email",
                "sms",
                "linkedin_dm",
                "whatsapp",
                "instagram_dm",
                "status",
            ],
        )
        writer.writeheader()

        for row_num, row in enumerate(reader, start=1):
            processed_count += 1
            profile_text = _extract_profile_text_from_row(row, preferred_fields)

            if not profile_text:
                writer.writerow(
                    {
                        "row_number": row_num,
                        "profile_text": "",
                        "persona_summary": "",
                        "email": "",
                        "sms": "",
                        "linkedin_dm": "",
                        "whatsapp": "",
                        "instagram_dm": "",
                        "status": "skipped_empty_profile",
                    }
                )
                continue

            try:
                result = _process_profile_text(profile_text)
                persona = result["persona"]
                messages = result["messages"]
                success_count += 1

                writer.writerow(
                    {
                        "row_number": row_num,
                        "profile_text": profile_text,
                        "persona_summary": persona.get("persona_summary", ""),
                        "email": messages.get("email", ""),
                        "sms": messages.get("sms", ""),
                        "linkedin_dm": messages.get("linkedin_dm", ""),
                        "whatsapp": messages.get("whatsapp", ""),
                        "instagram_dm": messages.get("instagram_dm", ""),
                        "status": "ok",
                    }
                )
            except Exception as exc:
                writer.writerow(
                    {
                        "row_number": row_num,
                        "profile_text": profile_text,
                        "persona_summary": "",
                        "email": "",
                        "sms": "",
                        "linkedin_dm": "",
                        "whatsapp": "",
                        "instagram_dm": "",
                        "status": f"error: {exc}",
                    }
                )

    print(f"\nBatch complete. Processed: {processed_count}, Success: {success_count}")
    print(f"Output saved to: {output_path}")



def _query_memory() -> None:
    query = input("\nEnter search text for similar personas: ").strip()
    if not query:
        print("Query is required.")
        return

    top_k_raw = input("Top K results (default 3): ").strip()
    top_k = int(top_k_raw) if top_k_raw.isdigit() else 3

    results = retrieve_similar(query, top_k=top_k)
    if not results:
        print("No similar personas found.")
        return

    print(f"\nFound {len(results)} similar personas:")
    for idx, persona in enumerate(results, start=1):
        summary = persona.get("persona_summary", "No summary")
        print(f"{idx}. {summary}")
        print(json.dumps(persona, indent=2)[:800])
        print()



def main() -> None:
    while True:
        _print_menu()
        choice = input("\nSelect an option: ").strip()

        if choice == "1":
            _generate_from_single_profile()
        elif choice == "2":
            _batch_process_csv()
        elif choice == "3":
            _query_memory()
        elif choice == "0":
            print("Exiting.")
            break
        else:
            print("Invalid choice. Select 0, 1, 2, or 3.")


if __name__ == "__main__":
    main()
