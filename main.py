from core.pipeline import run_pipeline
from core.rag_engine import ask_question


def main() -> None:
    source = input("Enter YouTube URL or local file path: ").strip()
    language = input("Language (english/hinglish): ").strip().lower() or "english"
    if language not in ("english", "hinglish"):
        print(f"Unknown language '{language}', using english.")
        language = "english"

    print("Starting Recall IQ…")
    result = run_pipeline(source, language)

    print("\n" + "=" * 60)
    print(f"📌 Title: {result['title']}")
    print(f"\n📋 Summary:\n{result['summary']}")
    print(f"\n✅ Action Items:\n{result['action_items']}")
    print(f"\n🔑 Key Decisions:\n{result['key_decisions']}")
    print(f"\n❓ Open Questions:\n{result['open_questions']}")
    print("=" * 60)

    print("\n💬 Chat with your meeting (type 'exit' to quit)\n")
    history: list[dict] = []
    while True:
        try:
            question = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            question = "exit"
        if question.lower() in ("exit", "quit", "q"):
            print("👋 Goodbye!")
            break
        if not question:
            continue
        answer = ask_question(result["rag_chain"], question, history)
        history += [{"role": "user", "content": question}, {"role": "assistant", "content": answer}]
        print(f"\n🤖 Assistant: {answer}\n")


if __name__ == "__main__":
    main()
