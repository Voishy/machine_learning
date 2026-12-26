# Progress report, 6 December 2023

A redacted copy of the team's progress report. The text is the original wording, typos included.

Removed: team member names, IDs and universities, links, screenshots and file metadata.

SHA-256 of the unredacted `.docx` (kept private): `8650a0f1934084b2cbe2942d233e00365258c8e9facbb536073f7cc393f5ba92`

---

**Project Progress Description:**

On the side of Mobile Development, the work has reached about 40%. The Design Planning stage (through wireframe [link removed]) and UI Design [link removed] have been carried out, and now it has entered the Application Development stage, which includes the conversion of UI design to code and API connections. The stage that has not been passed yet is Application Testing.

In overall Cloud Development, the current progress of the work has reached about 30%. Currently, the cloud itself has prepared the API for the article data in Google Cloud Skill Boost. We are awaiting the completion of the machine learning modeling process before proceeding to the deployment stage of the machine learning to the cloud.

Our project from the Machine Learning part, started by assembling the necessary data. We opted for the Buckeye dataset, featuring recordings from 40 speakers, each contributing multiple tracks. This dataset not only includes audio files but also comes with transcript files containing forced alignment for both phonemes and words. The data cleaning process includes removing irrelevant data such as laughter, noise, and other elements that don't contribute to our primary goal of phoneme recognition. This process aims to streamline the dataset, focusing only on the relevant information necessary for training the model. Data extraction refers to the process of converting raw audio data into a set of relevant and informative features that can be used as input to a machine learning model. So on this occasion we are using MFCCs. Mel-Frequency Cepstral Coefficients (MFCCs) are commonly used in speech and audio signal processing, including pronunciation training in machine learning. In the code, It uses the librosa library for audio processing, loading the audio file and computing the MFCCs with the librosa.feature.mfcc function. The choice of MFCCs in this code is driven by their effectiveness in capturing speech characteristics and their standard usage in speech-related tasks. So far, the current percentage of our part is around 30% completed.

**If the complete capstone is 100%, tell us how many percent of your group's project has been completed. Please describe the reason for your percentage.**

Our group's project, encompassing Mobile Development, Cloud Development, and Machine Learning, has achieved an overall completion of approximately 33%. In Mobile Development, which accounts for 40% completion, we have successfully navigated through the Design Planning and UI Design stages and are currently engaged in the Application Development phase, focusing on translating UI designs into code and establishing API connections, with Application Testing yet to be initiated. Meanwhile, Cloud Development stands at 30% completion; having prepared the API for article data in Google Cloud Skill Boost, we are now awaiting the finalization of the machine learning modeling process before advancing to the deployment stage. Similarly, the Machine Learning segment, also 30% complete, has involved meticulous assembly and cleansing of the Buckeye dataset, comprising audio and transcript files, and the application of Mel-Frequency Cepstral Coefficients (MFCCs) for feature extraction using the librosa library. This thorough process is pivotal for achieving our goal of phoneme recognition, and while significant progress has been made, further stages in the machine learning process remain to be undertaken, marking a crucial phase in our project's journey towards completion.
