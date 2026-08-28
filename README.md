\# VisionGuard AI



AI-Powered Image Quality \& Defect Detection System



VisionGuard AI is a full-stack computer vision application that automatically analyzes uploaded images and determines their visual quality.



The system uses computer vision features and a trained Random Forest machine-learning model to detect common image-quality problems such as:



\- Blur / insufficient sharpness

\- Underexposure

\- Overexposure

\- Image noise

\- Severe image degradation

\- Potential visual defects

\- Clean / acceptable images



The application provides a REST API, web interface, SQLite database for analysis history, and an explainable image-quality assessment.



\---



\## Project Features



\### AI / Machine Learning



\- Computer vision feature extraction using OpenCV

\- Random Forest classification model

\- 7 image-quality classes

\- 9 engineered image-quality features

\- Confidence scores and class probabilities

\- Feature importance analysis

\- Evaluation using an unseen test dataset

\- Confusion matrix

\- Classification report



\### Image Quality Analysis



The system extracts:



\- Brightness

\- Contrast

\- Sharpness

\- Noise

\- Entropy

\- Saturation

\- Edge density

\- Dark pixel ratio

\- Bright pixel ratio



\### Backend



\- FastAPI REST API

\- Image upload endpoint

\- Input validation

\- Invalid-image handling

\- AI inference

\- Quality scoring

\- SQLite database

\- Analysis history endpoint

\- Health-check endpoint

\- Automatic API documentation with Swagger UI



\### Frontend



\- Image upload interface

\- Image preview

\- Quality score

\- Quality label

\- Detected issues

\- Severity

\- Confidence

\- Image statistics

\- Prediction probabilities

\- Analysis history

\- Loading and error handling

\- Responsive interface



\---



\# System Architecture



```text

&#x20;               User

&#x20;                 |

&#x20;                 v

&#x20;       +-------------------+

&#x20;       |   Web Frontend    |

&#x20;       | HTML/CSS/JavaScript|

&#x20;       +---------+---------+

&#x20;                 |

&#x20;                 | HTTP REST API

&#x20;                 v

&#x20;       +-------------------+

&#x20;       |     FastAPI       |

&#x20;       |     Backend       |

&#x20;       +---------+---------+

&#x20;                 |

&#x20;         +-------+-------+

&#x20;         |               |

&#x20;         v               v

&#x20;+----------------+  +----------------+

&#x20;| Feature        |  | Random Forest  |

&#x20;| Extraction     |->| ML Model       |

&#x20;| OpenCV         |  |                |

&#x20;+----------------+  +-------+--------+

&#x20;                           |

&#x20;                           v

&#x20;                   Quality Assessment

&#x20;                           |

&#x20;            +--------------+--------------+

&#x20;            |                             |

&#x20;            v                             v

&#x20;     Quality Score                  SQLite Database

&#x20;                                     Analysis History

