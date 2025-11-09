import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from querier import querier_process


def querier_tester():
    try:
        print("Starting Querier Agent Test")

        question = "Veri kayıt sistemi” neyi ifade eder?"
        context = [
            "data/querier_data/Test_KVKK.pdf"
        ]
       
   

        msg = querier_process(question, context)
        print(msg.content)
        with open("data/querier_data/querier_result.txt", "w", encoding="utf-8") as file:
            file.write(str(msg.content))

    except Exception as e:
        print("Test Failed:", e)

    finally:
        print("Querier Agent Test Ended")


if __name__ == "__main__":
    querier_tester()
