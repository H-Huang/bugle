# Terms of Use & User Responsibility

**Effective Date:** December 30, 2026  
**Software License:** [MIT License](LICENSE)

By installing or using Bugle, you agree to the following terms in addition to the [MIT License](LICENSE).

## 1. Open-Source Software Provided "AS IS"

Bugle is free, open-source software licensed under the [MIT License](LICENSE). As stated in the MIT License, the software is provided **"AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED**, and the authors and copyright holders are not liable for any claim, damages, or other liability arising from your use of the software.

## 2. Your Legal Responsibility for Audio, Call & Screen Recording

Bugle includes local audio transcription, call/meeting recording, speaker diarization, and screen memory ("Dashcam") tools that run entirely on your device. **You — not Bugle's authors or contributors — are solely responsible for how you configure and use these features**, including:

- **Call & Conversation Recording Consent Laws:** Many jurisdictions (including California, Illinois, Florida, Washington, Pennsylvania, Massachusetts, Maryland, and EU Member States) legally require **all-party (two-party) consent** before recording or transcribing confidential calls or private conversations — **even when recordings stay strictly local on your device**. Bugle does **not** automatically announce itself or join calls as a visible bot. Before enabling Record Mode or Auto System Audio, you must inform participants and obtain any legally required consent.
- **Stealth Mode:** Stealth Mode hides Bugle's local HUD window from screen shares to keep your desktop clean. You may **not** use Stealth Mode or any Bugle feature to unlawfully intercept or covertly record conversations in violation of applicable wiretapping, eavesdropping, or privacy laws.
- **Workplace, NDA & Regulated Data:** If you use Bugle on a work device or around confidential, medical (HIPAA), financial (PCI-DSS/GLBA), legal, or client-NDA material, you are responsible for complying with your employer's policies, contractual NDAs, and data-protection rules (for example, by adding sensitive apps to Privacy Guard's Blocked Apps list or pausing Dashcam).
- **Biometric & Voiceprint Laws:** Owner Voice Lock stores a local voiceprint embedding on your device for your personal use. If you deploy Bugle in a commercial or workplace setting, you are responsible for any applicable biometric notice/consent requirements (such as Illinois BIPA, Texas CUBI, or GDPR).

## 3. Third-Party Models, Services & Connected Agents

- **On-Device ML Models:** Local models downloaded to your device remain subject to their respective open-source licenses listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) (including MIT, Apache-2.0, BSD-2-Clause, and CC BY 4.0). If you redistribute modified model weights (such as fine-tuned Parakeet LoRA overlays), you must comply with the upstream model license (e.g., CC BY 4.0 attribution and modification notice).
- **Optional External Services:** Any cloud LLM, cloud STT/TTS provider, Ollama model (including non-OSI models you manually select), webhook endpoint, or MCP-connected coding agent you configure is governed by that third party's own terms and privacy policy.

## 4. No Formal Legal Advice

In-app notices, documentation, and defaults are provided for convenience and safety hygiene only and do not constitute legal advice. If you have questions about recording consent or enterprise compliance in your jurisdiction, consult a qualified attorney.
