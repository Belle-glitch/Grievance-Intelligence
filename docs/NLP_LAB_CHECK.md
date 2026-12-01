# Eight live Complaint Lab results

These results came from the running Complaint Lab. A model score describes how strongly the model chose a category. Short phrases show no model score.

- **Hindi.** “हैंडपंप से एक बूंद भी नहीं आ रही है। मिस्त्री ने बताया कि स्टोर में पुर्जे खत्म हैं।” was detected as Hindi. The result was **handpump, no water**. The model score was above 99.99%. It highlighted “पुर्जे खत्म हैं” as a cause clue.
- **Hinglish spelling variants.** “Paip lain ke joint se paanee leek ho raha hai. Pichle hafte phir se clamp laga diya, lekin ab paanee sadak par beh raha hai.” was detected as Hinglish. The result was **pipeline leak**. The model score was above 99.99%. It highlighted “phir se clamp laga diya” as a cause clue.
- **English.** “The tap water smells foul. The ticket was marked fixed without verification, and the smell remains.” was detected as English. The result was **water quality, foul smell**. The model score was 100%. It highlighted “marked fixed without verification” as a cause clue.
- **Fictional name and phone.** “Kesarpani mein handpump se paani nahi aa raha hai. Team ke paas spare part hi nahi tha. Mera naam [PERSON] hai. Phone [PHONE].” was detected as Hinglish. The result was **handpump, no water**. The model score was above 99.99%. It highlighted “spare part hi nahi tha” as a cause clue. Both fictional identifiers were masked throughout the response.
- **Original two-word case.** “Paani nahi” was detected as Hinglish. The result was **no water supply**. No model score was shown.
- **Lowercase two-word case.** “paani nahi” was detected as Hinglish. The result was **no water supply**. No model score was shown.
- **Four-word supply report.** “pani nahi aa raha” was detected as Hinglish. The result was **no water supply**. No model score was shown.
- **Unclear tap fault.** “nal kharab” was detected as Hinglish. The result was **Needs review**. No model score was shown. The wording needs more detail to identify a particular fault.

All eight results looked appropriate for these inputs, including the referral for the ambiguous tap complaint.
