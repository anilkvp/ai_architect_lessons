import tiktoken


def test_tiktoken():
    enc = tiktoken.encoding_for_model("gpt-4")
    english = "The transformer architecture processes input sequence in parallel"
    print(f"English: {len(english.split())} words -> {len(enc.encode(english))} tokens")

    hindi = "ट्रांसफार्मर आर्किटेक्चर इनपुट सीक्वेंस को समानांतर में प्रोसेस करता है"
    print(f"Hindi: {len(hindi.split())} words -> {len(enc.encode(hindi))} tokens")

    code = "def attenstion(Q, K, V): return softmax(Q @ K.T @ V.T)"
    print(f"Code: {len(code.split())} words -> {len(enc.encode(code))} tokens")


def token_visulization(text: str):
    enc = tiktoken.encoding_for_model("gpt-4")

    tokens = enc.encode(text)
    for token in tokens:
        token_str = enc.decode([token])
        print(f"    {token:>6} -> {token_str}")
    print(f"Total tokens: {len(tokens)}")


def main():
    # test_tiktoken()
    token_visulization("transformer architecture is fascinating")
    token_visulization("un" + "break" + "able")


if __name__ == "__main__":
    main()
