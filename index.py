{
  "cells": [
    {
      "cell_type": "code",
      "execution_count": 56,
      "metadata": {
        "id": "hBSeD3pqrOYL"
      },
      "outputs": [],
      "source": [
        "#importing req. Lib.\n",
        "import pandas as pd\n",
        "import numpy as np\n",
        "import seaborn as sns\n",
        "import matplotlib.pyplot as plt\n",
        "import re\n",
        "import nltk\n",
        "from nltk.corpus import stopwords\n",
        "from sklearn.model_selection import train_test_split\n",
        "from mlxtend.plotting import plot_confusion_matrix\n",
        "from sklearn.tree import DecisionTreeClassifier\n",
        "from sklearn.ensemble import RandomForestClassifier\n",
        "from sklearn.metrics import accuracy_score,confusion_matrix,classification_report"
      ]
    },
    {
      "cell_type": "code",
      "execution_count": 57,
      "metadata": {},
      "outputs": [
        {
          "name": "stdout",
          "output_type": "stream",
          "text": [
            "Defaulting to user installation because normal site-packages is not writeable\n",
            "Requirement already satisfied: mlxtend in c:\\users\\hp\\appdata\\roaming\\python\\python310\\site-packages (0.23.4)\n",
            "Requirement already satisfied: scipy>=1.2.1 in c:\\users\\hp\\appdata\\roaming\\python\\python310\\site-packages (from mlxtend) (1.15.3)\n",
            "Requirement already satisfied: numpy>=1.16.2 in c:\\users\\hp\\appdata\\roaming\\python\\python310\\site-packages (from mlxtend) (2.2.6)\n",
            "Requirement already satisfied: pandas>=0.24.2 in c:\\users\\hp\\appdata\\roaming\\python\\python310\\site-packages (from mlxtend) (2.3.2)\n",
            "Requirement already satisfied: scikit-learn>=1.3.1 in c:\\users\\hp\\appdata\\roaming\\python\\python310\\site-packages (from mlxtend) (1.6.1)\n",
            "Requirement already satisfied: matplotlib>=3.0.0 in c:\\users\\hp\\appdata\\roaming\\python\\python310\\site-packages (from mlxtend) (3.9.0)\n",
            "Requirement already satisfied: joblib>=0.13.2 in c:\\users\\hp\\appdata\\roaming\\python\\python310\\site-packages (from mlxtend) (1.5.2)\n",
            "Requirement already satisfied: contourpy>=1.0.1 in c:\\users\\hp\\appdata\\roaming\\python\\python310\\site-packages (from matplotlib>=3.0.0->mlxtend) (1.0.6)\n",
            "Requirement already satisfied: cycler>=0.10 in c:\\users\\hp\\appdata\\roaming\\python\\python310\\site-packages (from matplotlib>=3.0.0->mlxtend) (0.11.0)\n",
            "Requirement already satisfied: fonttools>=4.22.0 in c:\\users\\hp\\appdata\\roaming\\python\\python310\\site-packages (from matplotlib>=3.0.0->mlxtend) (4.38.0)\n",
            "Requirement already satisfied: kiwisolver>=1.3.1 in c:\\users\\hp\\appdata\\roaming\\python\\python310\\site-packages (from matplotlib>=3.0.0->mlxtend) (1.4.4)\n",
            "Requirement already satisfied: packaging>=20.0 in c:\\users\\hp\\appdata\\roaming\\python\\python310\\site-packages (from matplotlib>=3.0.0->mlxtend) (23.0)\n",
            "Requirement already satisfied: pillow>=8 in c:\\users\\hp\\appdata\\roaming\\python\\python310\\site-packages (from matplotlib>=3.0.0->mlxtend) (11.0.0)\n",
            "Requirement already satisfied: pyparsing>=2.3.1 in c:\\users\\hp\\appdata\\roaming\\python\\python310\\site-packages (from matplotlib>=3.0.0->mlxtend) (3.0.9)\n",
            "Requirement already satisfied: python-dateutil>=2.7 in c:\\users\\hp\\appdata\\roaming\\python\\python310\\site-packages (from matplotlib>=3.0.0->mlxtend) (2.9.0.post0)\n",
            "Requirement already satisfied: pytz>=2020.1 in c:\\users\\hp\\appdata\\roaming\\python\\python310\\site-packages (from pandas>=0.24.2->mlxtend) (2025.2)\n",
            "Requirement already satisfied: tzdata>=2022.7 in c:\\users\\hp\\appdata\\roaming\\python\\python310\\site-packages (from pandas>=0.24.2->mlxtend) (2025.2)\n",
            "Requirement already satisfied: six>=1.5 in c:\\users\\hp\\appdata\\roaming\\python\\python310\\site-packages (from python-dateutil>=2.7->matplotlib>=3.0.0->mlxtend) (1.17.0)\n",
            "Requirement already satisfied: threadpoolctl>=3.1.0 in c:\\users\\hp\\appdata\\roaming\\python\\python310\\site-packages (from scikit-learn>=1.3.1->mlxtend) (3.6.0)\n",
            "Note: you may need to restart the kernel to use updated packages.\n"
          ]
        },
        {
          "name": "stderr",
          "output_type": "stream",
          "text": [
            "\n",
            "[notice] A new release of pip is available: 25.3 -> 26.0.1\n",
            "[notice] To update, run: python.exe -m pip install --upgrade pip\n"
          ]
        }
      ],
      "source": [
        "pip install mlxtend\n"
      ]
    },
    {
      "cell_type": "markdown",
      "metadata": {
        "id": "KppRrzQ7s-Gb"
      },
      "source": [
        "## **Problem Statement**\n",
        "\n",
        "**Objective**\n",
        "\n",
        "You are given a data of US Airline tweets and their sentiment. The task is to do sentiment analysis about the problems of each major U.S. airline. Twitter data was scraped from February of 2015 and contributors were asked to first classify positive, negative, and neutral tweets, followed by categorizing negative reasons (such as \"late flight\" or \"rude service\")."
      ]
    },
    {
      "cell_type": "code",
      "execution_count": 58,
      "metadata": {
        "id": "wbFyZ_0ktf2_"
      },
      "outputs": [],
      "source": [
        "#load our data set\n",
        "data = pd.read_csv('Tweets.csv')"
      ]
    },
    {
      "cell_type": "code",
      "execution_count": 59,
      "metadata": {
        "colab": {
          "base_uri": "https://localhost:8080/"
        },
        "id": "41FYBCaS_YzV",
        "outputId": "98455457-cdf2-4910-ccf2-5b716009982f"
      },
      "outputs": [
        {
          "data": {
            "text/plain": [
              "(14640, 15)"
            ]
          },
          "execution_count": 59,
          "metadata": {},
          "output_type": "execute_result"
        }
      ],
      "source": [
        "data.shape"
      ]
    },
    {
      "cell_type": "code",
      "execution_count": 60,
      "metadata": {
        "colab": {
          "base_uri": "https://localhost:8080/",
          "height": 452
        },
        "id": "bzcg27aitx5y",
        "outputId": "a9499fdf-3838-4d8b-a19e-7cbe1d69cc25"
      },
      "outputs": [
        {
          "data": {
            "text/html": [
              "<div>\n",
              "<style scoped>\n",
              "    .dataframe tbody tr th:only-of-type {\n",
              "        vertical-align: middle;\n",
              "    }\n",
              "\n",
              "    .dataframe tbody tr th {\n",
              "        vertical-align: top;\n",
              "    }\n",
              "\n",
              "    .dataframe thead th {\n",
              "        text-align: right;\n",
              "    }\n",
              "</style>\n",
              "<table border=\"1\" class=\"dataframe\">\n",
              "  <thead>\n",
              "    <tr style=\"text-align: right;\">\n",
              "      <th></th>\n",
              "      <th>tweet_id</th>\n",
              "      <th>airline_sentiment</th>\n",
              "      <th>airline_sentiment_confidence</th>\n",
              "      <th>negativereason</th>\n",
              "      <th>negativereason_confidence</th>\n",
              "      <th>airline</th>\n",
              "      <th>airline_sentiment_gold</th>\n",
              "      <th>name</th>\n",
              "      <th>negativereason_gold</th>\n",
              "      <th>retweet_count</th>\n",
              "      <th>text</th>\n",
              "      <th>tweet_coord</th>\n",
              "      <th>tweet_created</th>\n",
              "      <th>tweet_location</th>\n",
              "      <th>user_timezone</th>\n",
              "    </tr>\n",
              "  </thead>\n",
              "  <tbody>\n",
              "    <tr>\n",
              "      <th>0</th>\n",
              "      <td>570306133677760513</td>\n",
              "      <td>neutral</td>\n",
              "      <td>1.0000</td>\n",
              "      <td>NaN</td>\n",
              "      <td>NaN</td>\n",
              "      <td>Virgin America</td>\n",
              "      <td>NaN</td>\n",
              "      <td>cairdin</td>\n",
              "      <td>NaN</td>\n",
              "      <td>0</td>\n",
              "      <td>@VirginAmerica What @dhepburn said.</td>\n",
              "      <td>NaN</td>\n",
              "      <td>2015-02-24 11:35:52 -0800</td>\n",
              "      <td>NaN</td>\n",
              "      <td>Eastern Time (US &amp; Canada)</td>\n",
              "    </tr>\n",
              "    <tr>\n",
              "      <th>1</th>\n",
              "      <td>570301130888122368</td>\n",
              "      <td>positive</td>\n",
              "      <td>0.3486</td>\n",
              "      <td>NaN</td>\n",
              "      <td>0.0000</td>\n",
              "      <td>Virgin America</td>\n",
              "      <td>NaN</td>\n",
              "      <td>jnardino</td>\n",
              "      <td>NaN</td>\n",
              "      <td>0</td>\n",
              "      <td>@VirginAmerica plus you've added commercials t...</td>\n",
              "      <td>NaN</td>\n",
              "      <td>2015-02-24 11:15:59 -0800</td>\n",
              "      <td>NaN</td>\n",
              "      <td>Pacific Time (US &amp; Canada)</td>\n",
              "    </tr>\n",
              "    <tr>\n",
              "      <th>2</th>\n",
              "      <td>570301083672813571</td>\n",
              "      <td>neutral</td>\n",
              "      <td>0.6837</td>\n",
              "      <td>NaN</td>\n",
              "      <td>NaN</td>\n",
              "      <td>Virgin America</td>\n",
              "      <td>NaN</td>\n",
              "      <td>yvonnalynn</td>\n",
              "      <td>NaN</td>\n",
              "      <td>0</td>\n",
              "      <td>@VirginAmerica I didn't today... Must mean I n...</td>\n",
              "      <td>NaN</td>\n",
              "      <td>2015-02-24 11:15:48 -0800</td>\n",
              "      <td>Lets Play</td>\n",
              "      <td>Central Time (US &amp; Canada)</td>\n",
              "    </tr>\n",
              "    <tr>\n",
              "      <th>3</th>\n",
              "      <td>570301031407624196</td>\n",
              "      <td>negative</td>\n",
              "      <td>1.0000</td>\n",
              "      <td>Bad Flight</td>\n",
              "      <td>0.7033</td>\n",
              "      <td>Virgin America</td>\n",
              "      <td>NaN</td>\n",
              "      <td>jnardino</td>\n",
              "      <td>NaN</td>\n",
              "      <td>0</td>\n",
              "      <td>@VirginAmerica it's really aggressive to blast...</td>\n",
              "      <td>NaN</td>\n",
              "      <td>2015-02-24 11:15:36 -0800</td>\n",
              "      <td>NaN</td>\n",
              "      <td>Pacific Time (US &amp; Canada)</td>\n",
              "    </tr>\n",
              "    <tr>\n",
              "      <th>4</th>\n",
              "      <td>570300817074462722</td>\n",
              "      <td>negative</td>\n",
              "      <td>1.0000</td>\n",
              "      <td>Can't Tell</td>\n",
              "      <td>1.0000</td>\n",
              "      <td>Virgin America</td>\n",
              "      <td>NaN</td>\n",
              "      <td>jnardino</td>\n",
              "      <td>NaN</td>\n",
              "      <td>0</td>\n",
              "      <td>@VirginAmerica and it's a really big bad thing...</td>\n",
              "      <td>NaN</td>\n",
              "      <td>2015-02-24 11:14:45 -0800</td>\n",
              "      <td>NaN</td>\n",
              "      <td>Pacific Time (US &amp; Canada)</td>\n",
              "    </tr>\n",
              "  </tbody>\n",
              "</table>\n",
              "</div>"
            ],
            "text/plain": [
              "             tweet_id airline_sentiment  airline_sentiment_confidence  \\\n",
              "0  570306133677760513           neutral                        1.0000   \n",
              "1  570301130888122368          positive                        0.3486   \n",
              "2  570301083672813571           neutral                        0.6837   \n",
              "3  570301031407624196          negative                        1.0000   \n",
              "4  570300817074462722          negative                        1.0000   \n",
              "\n",
              "  negativereason  negativereason_confidence         airline  \\\n",
              "0            NaN                        NaN  Virgin America   \n",
              "1            NaN                     0.0000  Virgin America   \n",
              "2            NaN                        NaN  Virgin America   \n",
              "3     Bad Flight                     0.7033  Virgin America   \n",
              "4     Can't Tell                     1.0000  Virgin America   \n",
              "\n",
              "  airline_sentiment_gold        name negativereason_gold  retweet_count  \\\n",
              "0                    NaN     cairdin                 NaN              0   \n",
              "1                    NaN    jnardino                 NaN              0   \n",
              "2                    NaN  yvonnalynn                 NaN              0   \n",
              "3                    NaN    jnardino                 NaN              0   \n",
              "4                    NaN    jnardino                 NaN              0   \n",
              "\n",
              "                                                text tweet_coord  \\\n",
              "0                @VirginAmerica What @dhepburn said.         NaN   \n",
              "1  @VirginAmerica plus you've added commercials t...         NaN   \n",
              "2  @VirginAmerica I didn't today... Must mean I n...         NaN   \n",
              "3  @VirginAmerica it's really aggressive to blast...         NaN   \n",
              "4  @VirginAmerica and it's a really big bad thing...         NaN   \n",
              "\n",
              "               tweet_created tweet_location               user_timezone  \n",
              "0  2015-02-24 11:35:52 -0800            NaN  Eastern Time (US & Canada)  \n",
              "1  2015-02-24 11:15:59 -0800            NaN  Pacific Time (US & Canada)  \n",
              "2  2015-02-24 11:15:48 -0800      Lets Play  Central Time (US & Canada)  \n",
              "3  2015-02-24 11:15:36 -0800            NaN  Pacific Time (US & Canada)  \n",
              "4  2015-02-24 11:14:45 -0800            NaN  Pacific Time (US & Canada)  "
            ]
          },
          "execution_count": 60,
          "metadata": {},
          "output_type": "execute_result"
        }
      ],
      "source": [
        "#looking into our data\n",
        "data.head()"
      ]
    },
    {
      "cell_type": "code",
      "execution_count": 61,
      "metadata": {
        "colab": {
          "base_uri": "https://localhost:8080/",
          "height": 486
        },
        "id": "JJqtEe-0tzy3",
        "outputId": "e8617a32-3796-433f-9e4f-1d9c6567135c"
      },
      "outputs": [
        {
          "data": {
            "text/html": [
              "<div>\n",
              "<style scoped>\n",
              "    .dataframe tbody tr th:only-of-type {\n",
              "        vertical-align: middle;\n",
              "    }\n",
              "\n",
              "    .dataframe tbody tr th {\n",
              "        vertical-align: top;\n",
              "    }\n",
              "\n",
              "    .dataframe thead th {\n",
              "        text-align: right;\n",
              "    }\n",
              "</style>\n",
              "<table border=\"1\" class=\"dataframe\">\n",
              "  <thead>\n",
              "    <tr style=\"text-align: right;\">\n",
              "      <th></th>\n",
              "      <th>tweet_id</th>\n",
              "      <th>airline_sentiment</th>\n",
              "      <th>airline_sentiment_confidence</th>\n",
              "      <th>negativereason</th>\n",
              "      <th>negativereason_confidence</th>\n",
              "      <th>airline</th>\n",
              "      <th>airline_sentiment_gold</th>\n",
              "      <th>name</th>\n",
              "      <th>negativereason_gold</th>\n",
              "      <th>retweet_count</th>\n",
              "      <th>text</th>\n",
              "      <th>tweet_coord</th>\n",
              "      <th>tweet_created</th>\n",
              "      <th>tweet_location</th>\n",
              "      <th>user_timezone</th>\n",
              "    </tr>\n",
              "  </thead>\n",
              "  <tbody>\n",
              "    <tr>\n",
              "      <th>14635</th>\n",
              "      <td>569587686496825344</td>\n",
              "      <td>positive</td>\n",
              "      <td>0.3487</td>\n",
              "      <td>NaN</td>\n",
              "      <td>0.0000</td>\n",
              "      <td>American</td>\n",
              "      <td>NaN</td>\n",
              "      <td>KristenReenders</td>\n",
              "      <td>NaN</td>\n",
              "      <td>0</td>\n",
              "      <td>@AmericanAir thank you we got on a different f...</td>\n",
              "      <td>NaN</td>\n",
              "      <td>2015-02-22 12:01:01 -0800</td>\n",
              "      <td>NaN</td>\n",
              "      <td>NaN</td>\n",
              "    </tr>\n",
              "    <tr>\n",
              "      <th>14636</th>\n",
              "      <td>569587371693355008</td>\n",
              "      <td>negative</td>\n",
              "      <td>1.0000</td>\n",
              "      <td>Customer Service Issue</td>\n",
              "      <td>1.0000</td>\n",
              "      <td>American</td>\n",
              "      <td>NaN</td>\n",
              "      <td>itsropes</td>\n",
              "      <td>NaN</td>\n",
              "      <td>0</td>\n",
              "      <td>@AmericanAir leaving over 20 minutes Late Flig...</td>\n",
              "      <td>NaN</td>\n",
              "      <td>2015-02-22 11:59:46 -0800</td>\n",
              "      <td>Texas</td>\n",
              "      <td>NaN</td>\n",
              "    </tr>\n",
              "    <tr>\n",
              "      <th>14637</th>\n",
              "      <td>569587242672398336</td>\n",
              "      <td>neutral</td>\n",
              "      <td>1.0000</td>\n",
              "      <td>NaN</td>\n",
              "      <td>NaN</td>\n",
              "      <td>American</td>\n",
              "      <td>NaN</td>\n",
              "      <td>sanyabun</td>\n",
              "      <td>NaN</td>\n",
              "      <td>0</td>\n",
              "      <td>@AmericanAir Please bring American Airlines to...</td>\n",
              "      <td>NaN</td>\n",
              "      <td>2015-02-22 11:59:15 -0800</td>\n",
              "      <td>Nigeria,lagos</td>\n",
              "      <td>NaN</td>\n",
              "    </tr>\n",
              "    <tr>\n",
              "      <th>14638</th>\n",
              "      <td>569587188687634433</td>\n",
              "      <td>negative</td>\n",
              "      <td>1.0000</td>\n",
              "      <td>Customer Service Issue</td>\n",
              "      <td>0.6659</td>\n",
              "      <td>American</td>\n",
              "      <td>NaN</td>\n",
              "      <td>SraJackson</td>\n",
              "      <td>NaN</td>\n",
              "      <td>0</td>\n",
              "      <td>@AmericanAir you have my money, you change my ...</td>\n",
              "      <td>NaN</td>\n",
              "      <td>2015-02-22 11:59:02 -0800</td>\n",
              "      <td>New Jersey</td>\n",
              "      <td>Eastern Time (US &amp; Canada)</td>\n",
              "    </tr>\n",
              "    <tr>\n",
              "      <th>14639</th>\n",
              "      <td>569587140490866689</td>\n",
              "      <td>neutral</td>\n",
              "      <td>0.6771</td>\n",
              "      <td>NaN</td>\n",
              "      <td>0.0000</td>\n",
              "      <td>American</td>\n",
              "      <td>NaN</td>\n",
              "      <td>daviddtwu</td>\n",
              "      <td>NaN</td>\n",
              "      <td>0</td>\n",
              "      <td>@AmericanAir we have 8 ppl so we need 2 know h...</td>\n",
              "      <td>NaN</td>\n",
              "      <td>2015-02-22 11:58:51 -0800</td>\n",
              "      <td>dallas, TX</td>\n",
              "      <td>NaN</td>\n",
              "    </tr>\n",
              "  </tbody>\n",
              "</table>\n",
              "</div>"
            ],
            "text/plain": [
              "                 tweet_id airline_sentiment  airline_sentiment_confidence  \\\n",
              "14635  569587686496825344          positive                        0.3487   \n",
              "14636  569587371693355008          negative                        1.0000   \n",
              "14637  569587242672398336           neutral                        1.0000   \n",
              "14638  569587188687634433          negative                        1.0000   \n",
              "14639  569587140490866689           neutral                        0.6771   \n",
              "\n",
              "               negativereason  negativereason_confidence   airline  \\\n",
              "14635                     NaN                     0.0000  American   \n",
              "14636  Customer Service Issue                     1.0000  American   \n",
              "14637                     NaN                        NaN  American   \n",
              "14638  Customer Service Issue                     0.6659  American   \n",
              "14639                     NaN                     0.0000  American   \n",
              "\n",
              "      airline_sentiment_gold             name negativereason_gold  \\\n",
              "14635                    NaN  KristenReenders                 NaN   \n",
              "14636                    NaN         itsropes                 NaN   \n",
              "14637                    NaN         sanyabun                 NaN   \n",
              "14638                    NaN       SraJackson                 NaN   \n",
              "14639                    NaN        daviddtwu                 NaN   \n",
              "\n",
              "       retweet_count                                               text  \\\n",
              "14635              0  @AmericanAir thank you we got on a different f...   \n",
              "14636              0  @AmericanAir leaving over 20 minutes Late Flig...   \n",
              "14637              0  @AmericanAir Please bring American Airlines to...   \n",
              "14638              0  @AmericanAir you have my money, you change my ...   \n",
              "14639              0  @AmericanAir we have 8 ppl so we need 2 know h...   \n",
              "\n",
              "      tweet_coord              tweet_created tweet_location  \\\n",
              "14635         NaN  2015-02-22 12:01:01 -0800            NaN   \n",
              "14636         NaN  2015-02-22 11:59:46 -0800          Texas   \n",
              "14637         NaN  2015-02-22 11:59:15 -0800  Nigeria,lagos   \n",
              "14638         NaN  2015-02-22 11:59:02 -0800     New Jersey   \n",
              "14639         NaN  2015-02-22 11:58:51 -0800     dallas, TX   \n",
              "\n",
              "                    user_timezone  \n",
              "14635                         NaN  \n",
              "14636                         NaN  \n",
              "14637                         NaN  \n",
              "14638  Eastern Time (US & Canada)  \n",
              "14639                         NaN  "
            ]
          },
          "execution_count": 61,
          "metadata": {},
          "output_type": "execute_result"
        }
      ],
      "source": [
        "#checking last 5 entries\n",
        "data.tail()"
      ]
    },
    {
      "cell_type": "code",
      "execution_count": 62,
      "metadata": {
        "colab": {
          "base_uri": "https://localhost:8080/"
        },
        "id": "t7YWhWR_uDlk",
        "outputId": "9bdd7d91-94d3-4405-aeb0-2ed454d6ffaf"
      },
      "outputs": [
        {
          "data": {
            "text/plain": [
              "Index(['tweet_id', 'airline_sentiment', 'airline_sentiment_confidence',\n",
              "       'negativereason', 'negativereason_confidence', 'airline',\n",
              "       'airline_sentiment_gold', 'name', 'negativereason_gold',\n",
              "       'retweet_count', 'text', 'tweet_coord', 'tweet_created',\n",
              "       'tweet_location', 'user_timezone'],\n",
              "      dtype='object')"
            ]
          },
          "execution_count": 62,
          "metadata": {},
          "output_type": "execute_result"
        }
      ],
      "source": [
        "#checking columns in our data\n",
        "data.columns"
      ]
    },
    {
      "cell_type": "code",
      "execution_count": 63,
      "metadata": {
        "colab": {
          "base_uri": "https://localhost:8080/"
        },
        "id": "K3IhqOUhup7A",
        "outputId": "5c012e81-b954-4949-d3a6-f243c35b4fd7"
      },
      "outputs": [
        {
          "name": "stdout",
          "output_type": "stream",
          "text": [
            "<class 'pandas.core.frame.DataFrame'>\n",
            "RangeIndex: 14640 entries, 0 to 14639\n",
            "Data columns (total 15 columns):\n",
            " #   Column                        Non-Null Count  Dtype  \n",
            "---  ------                        --------------  -----  \n",
            " 0   tweet_id                      14640 non-null  int64  \n",
            " 1   airline_sentiment             14640 non-null  object \n",
            " 2   airline_sentiment_confidence  14640 non-null  float64\n",
            " 3   negativereason                9178 non-null   object \n",
            " 4   negativereason_confidence     10522 non-null  float64\n",
            " 5   airline                       14640 non-null  object \n",
            " 6   airline_sentiment_gold        40 non-null     object \n",
            " 7   name                          14640 non-null  object \n",
            " 8   negativereason_gold           32 non-null     object \n",
            " 9   retweet_count                 14640 non-null  int64  \n",
            " 10  text                          14640 non-null  object \n",
            " 11  tweet_coord                   1019 non-null   object \n",
            " 12  tweet_created                 14640 non-null  object \n",
            " 13  tweet_location                9907 non-null   object \n",
            " 14  user_timezone                 9820 non-null   object \n",
            "dtypes: float64(2), int64(2), object(11)\n",
            "memory usage: 1.7+ MB\n"
          ]
        }
      ],
      "source": [
        "#checking info our data\n",
        "data.info()"
      ]
    },
    {
      "cell_type": "code",
      "execution_count": 64,
      "metadata": {
        "colab": {
          "base_uri": "https://localhost:8080/"
        },
        "id": "pgcq-jhquKPT",
        "outputId": "1c44d732-f990-4edc-ca02-80ccd93f8580"
      },
      "outputs": [
        {
          "data": {
            "text/plain": [
              "tweet_id                        14485\n",
              "airline_sentiment                   3\n",
              "airline_sentiment_confidence     1023\n",
              "negativereason                     10\n",
              "negativereason_confidence        1410\n",
              "airline                             6\n",
              "airline_sentiment_gold              3\n",
              "name                             7701\n",
              "negativereason_gold                13\n",
              "retweet_count                      18\n",
              "text                            14427\n",
              "tweet_coord                       832\n",
              "tweet_created                   14247\n",
              "tweet_location                   3081\n",
              "user_timezone                      85\n",
              "dtype: int64"
            ]
          },
          "execution_count": 64,
          "metadata": {},
          "output_type": "execute_result"
        }
      ],
      "source": [
        "#checking unique values\n",
        "data.nunique()"
      ]
    },
    {
      "cell_type": "code",
      "execution_count": 65,
      "metadata": {
        "colab": {
          "base_uri": "https://localhost:8080/"
        },
        "id": "VuKJ_u2cufiX",
        "outputId": "7d95952a-f86d-4ca1-9d7b-e78711218921"
      },
      "outputs": [
        {
          "data": {
            "text/plain": [
              "tweet_id                            0\n",
              "airline_sentiment                   0\n",
              "airline_sentiment_confidence        0\n",
              "negativereason                   5462\n",
              "negativereason_confidence        4118\n",
              "airline                             0\n",
              "airline_sentiment_gold          14600\n",
              "name                                0\n",
              "negativereason_gold             14608\n",
              "retweet_count                       0\n",
              "text                                0\n",
              "tweet_coord                     13621\n",
              "tweet_created                       0\n",
              "tweet_location                   4733\n",
              "user_timezone                    4820\n",
              "dtype: int64"
            ]
          },
          "execution_count": 65,
          "metadata": {},
          "output_type": "execute_result"
        }
      ],
      "source": [
        "#checking null values in our data\n",
        "data.isnull().sum()"
      ]
    },
    {
      "cell_type": "markdown",
      "metadata": {
        "id": "iTTDQvM3v7R8"
      },
      "source": [
        "# **Preprocessing on data**"
      ]
    },
    {
      "cell_type": "markdown",
      "metadata": {
        "id": "wkQmnNagwGQR"
      },
      "source": [
        "tweet_created column got the date recorts and showing type is object we have to change it of date time format"
      ]
    },
    {
      "cell_type": "code",
      "execution_count": 66,
      "metadata": {
        "id": "-BcWc6xUvFq5"
      },
      "outputs": [],
      "source": [
        "data['tweet_created'] = pd.to_datetime(data['tweet_created']).dt.date"
      ]
    },
    {
      "cell_type": "code",
      "execution_count": 67,
      "metadata": {
        "id": "_bXJqLGGy4mT"
      },
      "outputs": [],
      "source": [
        "data['tweet_created'] = pd.to_datetime(data['tweet_created'])"
      ]
    },
    {
      "cell_type": "code",
      "execution_count": 68,
      "metadata": {
        "colab": {
          "base_uri": "https://localhost:8080/"
        },
        "id": "C4WmcHVixDhk",
        "outputId": "d359e474-49c2-4cd2-c343-2bc55be7bdac"
      },
      "outputs": [
        {
          "name": "stdout",
          "output_type": "stream",
          "text": [
            "<class 'pandas.core.frame.DataFrame'>\n",
            "RangeIndex: 14640 entries, 0 to 14639\n",
            "Data columns (total 15 columns):\n",
            " #   Column                        Non-Null Count  Dtype         \n",
            "---  ------                        --------------  -----         \n",
            " 0   tweet_id                      14640 non-null  int64         \n",
            " 1   airline_sentiment             14640 non-null  object        \n",
            " 2   airline_sentiment_confidence  14640 non-null  float64       \n",
            " 3   negativereason                9178 non-null   object        \n",
            " 4   negativereason_confidence     10522 non-null  float64       \n",
            " 5   airline                       14640 non-null  object        \n",
            " 6   airline_sentiment_gold        40 non-null     object        \n",
            " 7   name                          14640 non-null  object        \n",
            " 8   negativereason_gold           32 non-null     object        \n",
            " 9   retweet_count                 14640 non-null  int64         \n",
            " 10  text                          14640 non-null  object        \n",
            " 11  tweet_coord                   1019 non-null   object        \n",
            " 12  tweet_created                 14640 non-null  datetime64[ns]\n",
            " 13  tweet_location                9907 non-null   object        \n",
            " 14  user_timezone                 9820 non-null   object        \n",
            "dtypes: datetime64[ns](1), float64(2), int64(2), object(10)\n",
            "memory usage: 1.7+ MB\n"
          ]
        }
      ],
      "source": [
        "data.info()"
      ]
    },
    {
      "cell_type": "code",
      "execution_count": 69,
      "metadata": {
        "colab": {
          "base_uri": "https://localhost:8080/",
          "height": 452
        },
        "id": "Iu3o-YqqxFdc",
        "outputId": "49e579b0-9b5c-41be-8dca-ff956aca8466"
      },
      "outputs": [
        {
          "data": {
            "text/html": [
              "<div>\n",
              "<style scoped>\n",
              "    .dataframe tbody tr th:only-of-type {\n",
              "        vertical-align: middle;\n",
              "    }\n",
              "\n",
              "    .dataframe tbody tr th {\n",
              "        vertical-align: top;\n",
              "    }\n",
              "\n",
              "    .dataframe thead th {\n",
              "        text-align: right;\n",
              "    }\n",
              "</style>\n",
              "<table border=\"1\" class=\"dataframe\">\n",
              "  <thead>\n",
              "    <tr style=\"text-align: right;\">\n",
              "      <th></th>\n",
              "      <th>tweet_id</th>\n",
              "      <th>airline_sentiment</th>\n",
              "      <th>airline_sentiment_confidence</th>\n",
              "      <th>negativereason</th>\n",
              "      <th>negativereason_confidence</th>\n",
              "      <th>airline</th>\n",
              "      <th>airline_sentiment_gold</th>\n",
              "      <th>name</th>\n",
              "      <th>negativereason_gold</th>\n",
              "      <th>retweet_count</th>\n",
              "      <th>text</th>\n",
              "      <th>tweet_coord</th>\n",
              "      <th>tweet_created</th>\n",
              "      <th>tweet_location</th>\n",
              "      <th>user_timezone</th>\n",
              "    </tr>\n",
              "  </thead>\n",
              "  <tbody>\n",
              "    <tr>\n",
              "      <th>0</th>\n",
              "      <td>570306133677760513</td>\n",
              "      <td>neutral</td>\n",
              "      <td>1.0000</td>\n",
              "      <td>NaN</td>\n",
              "      <td>NaN</td>\n",
              "      <td>Virgin America</td>\n",
              "      <td>NaN</td>\n",
              "      <td>cairdin</td>\n",
              "      <td>NaN</td>\n",
              "      <td>0</td>\n",
              "      <td>@VirginAmerica What @dhepburn said.</td>\n",
              "      <td>NaN</td>\n",
              "      <td>2015-02-24</td>\n",
              "      <td>NaN</td>\n",
              "      <td>Eastern Time (US &amp; Canada)</td>\n",
              "    </tr>\n",
              "    <tr>\n",
              "      <th>1</th>\n",
              "      <td>570301130888122368</td>\n",
              "      <td>positive</td>\n",
              "      <td>0.3486</td>\n",
              "      <td>NaN</td>\n",
              "      <td>0.0000</td>\n",
              "      <td>Virgin America</td>\n",
              "      <td>NaN</td>\n",
              "      <td>jnardino</td>\n",
              "      <td>NaN</td>\n",
              "      <td>0</td>\n",
              "      <td>@VirginAmerica plus you've added commercials t...</td>\n",
              "      <td>NaN</td>\n",
              "      <td>2015-02-24</td>\n",
              "      <td>NaN</td>\n",
              "      <td>Pacific Time (US &amp; Canada)</td>\n",
              "    </tr>\n",
              "    <tr>\n",
              "      <th>2</th>\n",
              "      <td>570301083672813571</td>\n",
              "      <td>neutral</td>\n",
              "      <td>0.6837</td>\n",
              "      <td>NaN</td>\n",
              "      <td>NaN</td>\n",
              "      <td>Virgin America</td>\n",
              "      <td>NaN</td>\n",
              "      <td>yvonnalynn</td>\n",
              "      <td>NaN</td>\n",
              "      <td>0</td>\n",
              "      <td>@VirginAmerica I didn't today... Must mean I n...</td>\n",
              "      <td>NaN</td>\n",
              "      <td>2015-02-24</td>\n",
              "      <td>Lets Play</td>\n",
              "      <td>Central Time (US &amp; Canada)</td>\n",
              "    </tr>\n",
              "    <tr>\n",
              "      <th>3</th>\n",
              "      <td>570301031407624196</td>\n",
              "      <td>negative</td>\n",
              "      <td>1.0000</td>\n",
              "      <td>Bad Flight</td>\n",
              "      <td>0.7033</td>\n",
              "      <td>Virgin America</td>\n",
              "      <td>NaN</td>\n",
              "      <td>jnardino</td>\n",
              "      <td>NaN</td>\n",
              "      <td>0</td>\n",
              "      <td>@VirginAmerica it's really aggressive to blast...</td>\n",
              "      <td>NaN</td>\n",
              "      <td>2015-02-24</td>\n",
              "      <td>NaN</td>\n",
              "      <td>Pacific Time (US &amp; Canada)</td>\n",
              "    </tr>\n",
              "    <tr>\n",
              "      <th>4</th>\n",
              "      <td>570300817074462722</td>\n",
              "      <td>negative</td>\n",
              "      <td>1.0000</td>\n",
              "      <td>Can't Tell</td>\n",
              "      <td>1.0000</td>\n",
              "      <td>Virgin America</td>\n",
              "      <td>NaN</td>\n",
              "      <td>jnardino</td>\n",
              "      <td>NaN</td>\n",
              "      <td>0</td>\n",
              "      <td>@VirginAmerica and it's a really big bad thing...</td>\n",
              "      <td>NaN</td>\n",
              "      <td>2015-02-24</td>\n",
              "      <td>NaN</td>\n",
              "      <td>Pacific Time (US &amp; Canada)</td>\n",
              "    </tr>\n",
              "  </tbody>\n",
              "</table>\n",
              "</div>"
            ],
            "text/plain": [
              "             tweet_id airline_sentiment  airline_sentiment_confidence  \\\n",
              "0  570306133677760513           neutral                        1.0000   \n",
              "1  570301130888122368          positive                        0.3486   \n",
              "2  570301083672813571           neutral                        0.6837   \n",
              "3  570301031407624196          negative                        1.0000   \n",
              "4  570300817074462722          negative                        1.0000   \n",
              "\n",
              "  negativereason  negativereason_confidence         airline  \\\n",
              "0            NaN                        NaN  Virgin America   \n",
              "1            NaN                     0.0000  Virgin America   \n",
              "2            NaN                        NaN  Virgin America   \n",
              "3     Bad Flight                     0.7033  Virgin America   \n",
              "4     Can't Tell                     1.0000  Virgin America   \n",
              "\n",
              "  airline_sentiment_gold        name negativereason_gold  retweet_count  \\\n",
              "0                    NaN     cairdin                 NaN              0   \n",
              "1                    NaN    jnardino                 NaN              0   \n",
              "2                    NaN  yvonnalynn                 NaN              0   \n",
              "3                    NaN    jnardino                 NaN              0   \n",
              "4                    NaN    jnardino                 NaN              0   \n",
              "\n",
              "                                                text tweet_coord  \\\n",
              "0                @VirginAmerica What @dhepburn said.         NaN   \n",
              "1  @VirginAmerica plus you've added commercials t...         NaN   \n",
              "2  @VirginAmerica I didn't today... Must mean I n...         NaN   \n",
              "3  @VirginAmerica it's really aggressive to blast...         NaN   \n",
              "4  @VirginAmerica and it's a really big bad thing...         NaN   \n",
              "\n",
              "  tweet_created tweet_location               user_timezone  \n",
              "0    2015-02-24            NaN  Eastern Time (US & Canada)  \n",
              "1    2015-02-24            NaN  Pacific Time (US & Canada)  \n",
              "2    2015-02-24      Lets Play  Central Time (US & Canada)  \n",
              "3    2015-02-24            NaN  Pacific Time (US & Canada)  \n",
              "4    2015-02-24            NaN  Pacific Time (US & Canada)  "
            ]
          },
          "execution_count": 69,
          "metadata": {},
          "output_type": "execute_result"
        }
      ],
      "source": [
        "data.head()"
      ]
    },
    {
      "cell_type": "code",
      "execution_count": 70,
      "metadata": {
        "colab": {
          "base_uri": "https://localhost:8080/"
        },
        "id": "yf9UXXcJxL4Z",
        "outputId": "965fdaca-d25e-41c8-fbe1-bf2b4ca2eef1"
      },
      "outputs": [
        {
          "data": {
            "text/plain": [
              "Timestamp('2015-02-16 00:00:00')"
            ]
          },
          "execution_count": 70,
          "metadata": {},
          "output_type": "execute_result"
        }
      ],
      "source": [
        "data['tweet_created'].min()"
      ]
    },
    {
      "cell_type": "code",
      "execution_count": 71,
      "metadata": {
        "colab": {
          "base_uri": "https://localhost:8080/"
        },
        "id": "0d17zq3XxbVr",
        "outputId": "fcc112ff-18d6-4fed-89be-2f9b929abf22"
      },
      "outputs": [
        {
          "data": {
            "text/plain": [
              "Timestamp('2015-02-24 00:00:00')"
            ]
          },
          "execution_count": 71,
          "metadata": {},
          "output_type": "execute_result"
        }
      ],
      "source": [
        "data['tweet_created'].max()"
      ]
    },
    {
      "cell_type": "markdown",
      "metadata": {
        "id": "LTR0nBypxsQz"
      },
      "source": [
        "we have data from 16th feb 2015 to 25 feb 2015 mins we have data of 9 days."
      ]
    },
    {
      "cell_type": "code",
      "execution_count": 72,
      "metadata": {
        "colab": {
          "base_uri": "https://localhost:8080/"
        },
        "id": "rKCkw51RxgjW",
        "outputId": "a73e2ebe-13e2-4ed6-b7d0-37dcb92f74bb"
      },
      "outputs": [
        {
          "data": {
            "text/plain": [
              "9"
            ]
          },
          "execution_count": 72,
          "metadata": {},
          "output_type": "execute_result"
        }
      ],
      "source": [
        "#checking uniques values in tweet_created columns\n",
        "data['tweet_created'].nunique()"
      ]
    },
    {
      "cell_type": "code",
      "execution_count": 73,
      "metadata": {
        "id": "JiLPH_IoyPFB"
      },
      "outputs": [],
      "source": [
        "numberoftweets = data.groupby('tweet_created').size()"
      ]
    },
    {
      "cell_type": "code",
      "execution_count": 74,
      "metadata": {
        "colab": {
          "base_uri": "https://localhost:8080/"
        },
        "id": "O4Cn0Mhg0Ei3",
        "outputId": "eb2c8f2b-32ff-4137-f511-5d0f14169ee6"
      },
      "outputs": [
        {
          "data": {
            "text/plain": [
              "dtype('int64')"
            ]
          },
          "execution_count": 74,
          "metadata": {},
          "output_type": "execute_result"
        }
      ],
      "source": [
        "numberoftweets.dtype"
      ]
    },
    {
      "cell_type": "code",
      "execution_count": 75,
      "metadata": {
        "colab": {
          "base_uri": "https://localhost:8080/"
        },
        "id": "K7a6eyk_2E-f",
        "outputId": "2cf5d8cc-6522-400d-e5b8-d8c7feca2763"
      },
      "outputs": [
        {
          "data": {
            "text/plain": [
              "tweet_created\n",
              "2015-02-16       4\n",
              "2015-02-17    1408\n",
              "2015-02-18    1344\n",
              "2015-02-19    1376\n",
              "2015-02-20    1500\n",
              "2015-02-21    1557\n",
              "2015-02-22    3079\n",
              "2015-02-23    3028\n",
              "2015-02-24    1344\n",
              "dtype: int64"
            ]
          },
          "execution_count": 75,
          "metadata": {},
          "output_type": "execute_result"
        }
      ],
      "source": [
        "numberoftweets"
      ]
    },
    {
      "cell_type": "markdown",
      "metadata": {
        "id": "jv86CeVU2pPd"
      },
      "source": [
        "here we can see tweets created every day"
      ]
    },
    {
      "cell_type": "markdown",
      "metadata": {
        "id": "-M-u6zr59tgU"
      },
      "source": [
        "# **treating with null values**"
      ]
    },
    {
      "cell_type": "code",
      "execution_count": 76,
      "metadata": {
        "colab": {
          "base_uri": "https://localhost:8080/"
        },
        "id": "joUDquqs2Rsn",
        "outputId": "85ff70b9-9400-44a4-f308-deae8cee1930"
      },
      "outputs": [
        {
          "data": {
            "text/plain": [
              "tweet_id                            0\n",
              "airline_sentiment                   0\n",
              "airline_sentiment_confidence        0\n",
              "negativereason                   5462\n",
              "negativereason_confidence        4118\n",
              "airline                             0\n",
              "airline_sentiment_gold          14600\n",
              "name                                0\n",
              "negativereason_gold             14608\n",
              "retweet_count                       0\n",
              "text                                0\n",
              "tweet_coord                     13621\n",
              "tweet_created                       0\n",
              "tweet_location                   4733\n",
              "user_timezone                    4820\n",
              "dtype: int64"
            ]
          },
          "execution_count": 76,
          "metadata": {},
          "output_type": "execute_result"
        }
      ],
      "source": [
        "data.isna().sum()"
      ]
    },
    {
      "cell_type": "markdown",
      "metadata": {
        "id": "xQDgU1Jp-cmj"
      },
      "source": [
        "in"
      ]
    },
    {
      "cell_type": "code",
      "execution_count": 77,
      "metadata": {
        "colab": {
          "base_uri": "https://localhost:8080/"
        },
        "id": "7a58BVJI2Zll",
        "outputId": "5a08b05e-e1b1-4391-dc42-ca95b738cfcd"
      },
      "outputs": [
        {
          "name": "stdout",
          "output_type": "stream",
          "text": [
            "Percentage null or na values in df\n"
          ]
        },
        {
          "data": {
            "text/plain": [
              "tweet_id                         0.00\n",
              "airline_sentiment                0.00\n",
              "airline_sentiment_confidence     0.00\n",
              "negativereason                  37.31\n",
              "negativereason_confidence       28.13\n",
              "airline                          0.00\n",
              "airline_sentiment_gold          99.73\n",
              "name                             0.00\n",
              "negativereason_gold             99.78\n",
              "retweet_count                    0.00\n",
              "text                             0.00\n",
              "tweet_coord                     93.04\n",
              "tweet_created                    0.00\n",
              "tweet_location                  32.33\n",
              "user_timezone                   32.92\n",
              "dtype: float64"
            ]
          },
          "execution_count": 77,
          "metadata": {},
          "output_type": "execute_result"
        }
      ],
      "source": [
        "print(\"Percentage null or na values in df\")\n",
        "((data.isnull() | data.isna()).sum() * 100 / data.index.size).round(2)"
      ]
    },
    {
      "cell_type": "markdown",
      "metadata": {
        "id": "stVZW6wr_6qi"
      },
      "source": [
        "**airline_sentiment_gold, negativereason_gold** have more than 99% missing data And **tweet_coord** have nearly 93% missing data. It will be better to delete these columns as they will not provide any constructive information"
      ]
    },
    {
      "cell_type": "code",
      "execution_count": 78,
      "metadata": {
        "colab": {
          "base_uri": "https://localhost:8080/",
          "height": 452
        },
        "id": "AcYVR9S0_y8x",
        "outputId": "e522b93b-e6e7-45ff-89cc-33b4a9f7447b"
      },
      "outputs": [
        {
          "data": {
            "text/html": [
              "<div>\n",
              "<style scoped>\n",
              "    .dataframe tbody tr th:only-of-type {\n",
              "        vertical-align: middle;\n",
              "    }\n",
              "\n",
              "    .dataframe tbody tr th {\n",
              "        vertical-align: top;\n",
              "    }\n",
              "\n",
              "    .dataframe thead th {\n",
              "        text-align: right;\n",
              "    }\n",
              "</style>\n",
              "<table border=\"1\" class=\"dataframe\">\n",
              "  <thead>\n",
              "    <tr style=\"text-align: right;\">\n",
              "      <th></th>\n",
              "      <th>tweet_id</th>\n",
              "      <th>airline_sentiment</th>\n",
              "      <th>airline_sentiment_confidence</th>\n",
              "      <th>negativereason</th>\n",
              "      <th>negativereason_confidence</th>\n",
              "      <th>airline</th>\n",
              "      <th>name</th>\n",
              "      <th>retweet_count</th>\n",
              "      <th>text</th>\n",
              "      <th>tweet_created</th>\n",
              "      <th>tweet_location</th>\n",
              "      <th>user_timezone</th>\n",
              "    </tr>\n",
              "  </thead>\n",
              "  <tbody>\n",
              "    <tr>\n",
              "      <th>0</th>\n",
              "      <td>570306133677760513</td>\n",
              "      <td>neutral</td>\n",
              "      <td>1.0000</td>\n",
              "      <td>NaN</td>\n",
              "      <td>NaN</td>\n",
              "      <td>Virgin America</td>\n",
              "      <td>cairdin</td>\n",
              "      <td>0</td>\n",
              "      <td>@VirginAmerica What @dhepburn said.</td>\n",
              "      <td>2015-02-24</td>\n",
              "      <td>NaN</td>\n",
              "      <td>Eastern Time (US &amp; Canada)</td>\n",
              "    </tr>\n",
              "    <tr>\n",
              "      <th>1</th>\n",
              "      <td>570301130888122368</td>\n",
              "      <td>positive</td>\n",
              "      <td>0.3486</td>\n",
              "      <td>NaN</td>\n",
              "      <td>0.0000</td>\n",
              "      <td>Virgin America</td>\n",
              "      <td>jnardino</td>\n",
              "      <td>0</td>\n",
              "      <td>@VirginAmerica plus you've added commercials t...</td>\n",
              "      <td>2015-02-24</td>\n",
              "      <td>NaN</td>\n",
              "      <td>Pacific Time (US &amp; Canada)</td>\n",
              "    </tr>\n",
              "    <tr>\n",
              "      <th>2</th>\n",
              "      <td>570301083672813571</td>\n",
              "      <td>neutral</td>\n",
              "      <td>0.6837</td>\n",
              "      <td>NaN</td>\n",
              "      <td>NaN</td>\n",
              "      <td>Virgin America</td>\n",
              "      <td>yvonnalynn</td>\n",
              "      <td>0</td>\n",
              "      <td>@VirginAmerica I didn't today... Must mean I n...</td>\n",
              "      <td>2015-02-24</td>\n",
              "      <td>Lets Play</td>\n",
              "      <td>Central Time (US &amp; Canada)</td>\n",
              "    </tr>\n",
              "    <tr>\n",
              "      <th>3</th>\n",
              "      <td>570301031407624196</td>\n",
              "      <td>negative</td>\n",
              "      <td>1.0000</td>\n",
              "      <td>Bad Flight</td>\n",
              "      <td>0.7033</td>\n",
              "      <td>Virgin America</td>\n",
              "      <td>jnardino</td>\n",
              "      <td>0</td>\n",
              "      <td>@VirginAmerica it's really aggressive to blast...</td>\n",
              "      <td>2015-02-24</td>\n",
              "      <td>NaN</td>\n",
              "      <td>Pacific Time (US &amp; Canada)</td>\n",
              "    </tr>\n",
              "    <tr>\n",
              "      <th>4</th>\n",
              "      <td>570300817074462722</td>\n",
              "      <td>negative</td>\n",
              "      <td>1.0000</td>\n",
              "      <td>Can't Tell</td>\n",
              "      <td>1.0000</td>\n",
              "      <td>Virgin America</td>\n",
              "      <td>jnardino</td>\n",
              "      <td>0</td>\n",
              "      <td>@VirginAmerica and it's a really big bad thing...</td>\n",
              "      <td>2015-02-24</td>\n",
              "      <td>NaN</td>\n",
              "      <td>Pacific Time (US &amp; Canada)</td>\n",
              "    </tr>\n",
              "  </tbody>\n",
              "</table>\n",
              "</div>"
            ],
            "text/plain": [
              "             tweet_id airline_sentiment  airline_sentiment_confidence  \\\n",
              "0  570306133677760513           neutral                        1.0000   \n",
              "1  570301130888122368          positive                        0.3486   \n",
              "2  570301083672813571           neutral                        0.6837   \n",
              "3  570301031407624196          negative                        1.0000   \n",
              "4  570300817074462722          negative                        1.0000   \n",
              "\n",
              "  negativereason  negativereason_confidence         airline        name  \\\n",
              "0            NaN                        NaN  Virgin America     cairdin   \n",
              "1            NaN                     0.0000  Virgin America    jnardino   \n",
              "2            NaN                        NaN  Virgin America  yvonnalynn   \n",
              "3     Bad Flight                     0.7033  Virgin America    jnardino   \n",
              "4     Can't Tell                     1.0000  Virgin America    jnardino   \n",
              "\n",
              "   retweet_count                                               text  \\\n",
              "0              0                @VirginAmerica What @dhepburn said.   \n",
              "1              0  @VirginAmerica plus you've added commercials t...   \n",
              "2              0  @VirginAmerica I didn't today... Must mean I n...   \n",
              "3              0  @VirginAmerica it's really aggressive to blast...   \n",
              "4              0  @VirginAmerica and it's a really big bad thing...   \n",
              "\n",
              "  tweet_created tweet_location               user_timezone  \n",
              "0    2015-02-24            NaN  Eastern Time (US & Canada)  \n",
              "1    2015-02-24            NaN  Pacific Time (US & Canada)  \n",
              "2    2015-02-24      Lets Play  Central Time (US & Canada)  \n",
              "3    2015-02-24            NaN  Pacific Time (US & Canada)  \n",
              "4    2015-02-24            NaN  Pacific Time (US & Canada)  "
            ]
          },
          "execution_count": 78,
          "metadata": {},
          "output_type": "execute_result"
        }
      ],
      "source": [
        "del data['tweet_coord']\n",
        "del data['airline_sentiment_gold']\n",
        "del data['negativereason_gold']\n",
        "data.head()"
      ]
    },
    {
      "cell_type": "code",
      "execution_count": 79,
      "metadata": {
        "id": "Wj8C_4gpE4Kz"
      },
      "outputs": [],
      "source": [
        "freq = data.groupby('negativereason').size()"
      ]
    },
    {
      "cell_type": "code",
      "execution_count": 80,
      "metadata": {
        "colab": {
          "base_uri": "https://localhost:8080/"
        },
        "id": "4-7xlYZUJC2G",
        "outputId": "6f57f0ef-76f6-4b30-bab0-7da4acfce815"
      },
      "outputs": [
        {
          "data": {
            "text/plain": [
              "negativereason\n",
              "Bad Flight                      580\n",
              "Can't Tell                     1190\n",
              "Cancelled Flight                847\n",
              "Customer Service Issue         2910\n",
              "Damaged Luggage                  74\n",
              "Flight Attendant Complaints     481\n",
              "Flight Booking Problems         529\n",
              "Late Flight                    1665\n",
              "Lost Luggage                    724\n",
              "longlines                       178\n",
              "dtype: int64"
            ]
          },
          "execution_count": 80,
          "metadata": {},
          "output_type": "execute_result"
        }
      ],
      "source": [
        "freq"
      ]
    },
    {
      "cell_type": "markdown",
      "metadata": {
        "id": "bpzwuePiJRqh"
      },
      "source": [
        "we cant fill it will affect in bad way for example we have positive reviwe and we fill the values with mode that means with Customer Service Issue  it is missmatch and can be affect on train model so we keep the data as it is."
      ]
    },
    {
      "cell_type": "markdown",
      "metadata": {
        "id": "5n5ziM4GJlhX"
      },
      "source": [
        "# **EDA**"
      ]
    },
    {
      "cell_type": "markdown",
      "metadata": {
        "id": "4TZAoB0FKiAn"
      },
      "source": [
        "### **Count of Type of Sentiment**"
      ]
    },
    {
      "cell_type": "code",
      "execution_count": 81,
      "metadata": {
        "colab": {
          "base_uri": "https://localhost:8080/",
          "height": 581
        },
        "id": "x7A2OUXsKiif",
        "outputId": "166d9c60-a376-49a2-9506-54c06eff418c"
      },
      "outputs": [
        {
          "data": {
            "text/plain": [
              "Text(0.5, 1.0, 'Count of Type of Sentiment')"
            ]
          },
          "execution_count": 81,
          "metadata": {},
          "output_type": "execute_result"
        },
        {
          "data": {
            "image/png": "iVBORw0KGgoAAAANSUhEUgAAA/YAAAIjCAYAAACpnIB8AAAAOXRFWHRTb2Z0d2FyZQBNYXRwbG90bGliIHZlcnNpb24zLjkuMCwgaHR0cHM6Ly9tYXRwbG90bGliLm9yZy80BEi2AAAACXBIWXMAAA9hAAAPYQGoP6dpAABO0ElEQVR4nO3dd3QV5f7+/WunQ8oONQUCoQlEUDokKDUQpCgIaqQjTU6QJi1fD0UFQWygIsg5CsgBxQYqVXoXEJQOAiaAQhIQkhCQlszzh0/mxzaUbEhIRt6vtfZamfu+98xnNllDrn1PsRmGYQgAAAAAAFiSS14XAAAAAAAA7hzBHgAAAAAACyPYAwAAAABgYQR7AAAAAAAsjGAPAAAAAICFEewBAAAAALAwgj0AAAAAABZGsAcAAAAAwMII9gAAAAAAWBjBHgAAC7h27ZqGDx+ukJAQubi4qG3btnld0j2XmJioDh06qEiRIrLZbJo8eXJel+SUtWvXymazae3atXldCgDgH4ZgDwCwjKNHj6pv374qW7asvLy85Ofnp/r162vKlCn6888/87o8SdIHH3ygWbNm5fh6P/74Y73xxhvq0KGDZs+ercGDB2cZM2vWLNlsttu+QkNDc7y+e2Hw4MFavny5YmNjNWfOHLVo0eKmY9PS0jRmzBhVqVJF3t7eKlKkiKpVq6aBAwfq5MmTuVpnbv0O3Cvz5s2z3JcmAHC/sxmGYeR1EQAA3M7ixYv11FNPydPTU127dlWVKlV05coVbdy4UV999ZW6d++uGTNm5HWZqlKliooWLZrjs7LR0dHauHGjfvvtt5uO+fXXX7V582aHtl69eqlOnTrq06eP2ebj42PJGf/AwEBFRkbqf//73y3HXb16VXXr1tXBgwfVrVs3VatWTWlpadq3b5++++47ffHFF2rUqFGu1Xmz34GMjAxduXJFHh4ecnHJv3MrrVu31t69exUfH5/XpQAAssktrwsAAOB24uLiFB0drdKlS2v16tUKCgoy+2JiYnTkyBEtXrw4DyvMfUlJSfL397/lmLJly6ps2bIObc8//7zKli2rzp0752J190Z2PgNJWrhwoX766SfNnTtXHTt2dOi7dOmSrly5kksV3pqLi4u8vLzyZNsAgH+2/Pt1MQAA/79JkyYpLS1NH330kUOoz1S+fHkNHDjQXL527ZpeffVVlStXTp6engoNDdX//d//6fLlyw7vs9lsGjt2bJb1hYaGqnv37uZy5inumzZt0pAhQ1SsWDF5e3urXbt2On36tMP79u3bp3Xr1pmnvd9uZvjChQt68cUXFRISIk9PT1WsWFFvvvmmMk+oi4+Pl81m05o1a7Rv3z5zvXdyRkBaWpq8vb0dPqtMv/32m1xdXTVhwgSHfV6/fr369u2rIkWKyM/PT127dtW5c+eyvH/p0qV69NFH5e3tLV9fX7Vq1Ur79u3LVl2//vqrnnrqKRUuXFgFCxZUvXr1HL6oyazFMAxNnTrV/Axu5ujRo5Kk+vXrZ+nLvITjegcPHlSHDh1UuHBheXl5qVatWvr2228dxuTE78CNrrFv1KiRqlSpot27d6thw4YqWLCgypcvry+//FKStG7dOtWtW1cFChRQxYoVtXLlyiz79Pvvv+u5555TQECAPD099eCDD+rjjz92GJO57c8//1zjx49XyZIl5eXlpaZNm+rIkSMO9SxevFjHjh2z/KUbAHA/IdgDAPK97777TmXLllVERES2xvfq1UujR49WjRo19M4776hhw4aaMGGCoqOj76qOF154Qbt27dKYMWPUr18/fffdd+rfv7/ZP3nyZJUsWVKVKlXSnDlzNGfOHL300ks3XZ9hGHr88cf1zjvvqEWLFnr77bdVsWJFDRs2TEOGDJEkFStWTHPmzFGlSpVUsmRJc72VK1d2un4fHx+1a9dO8+fPV3p6ukPfp59+KsMw1KlTJ4f2/v3768CBAxo7dqy6du2quXPnqm3btrr+Sr45c+aoVatW8vHx0euvv65Ro0Zp//79euSRR257OndiYqIiIiK0fPly/etf/9L48eN16dIlPf7441qwYIEkqUGDBpozZ44kqVmzZuZncDOlS5eWJH3yySe63RWH+/btU7169XTgwAGNHDlSb731lry9vdW2bVtz+9fL6d8BSTp37pxat26tunXratKkSfL09FR0dLTmz5+v6OhotWzZUhMnTtSFCxfUoUMHnT9/3uHzq1evnlauXKn+/ftrypQpKl++vHr27HnD6+QnTpyoBQsWaOjQoYqNjdUPP/zg8G/+0ksvqVq1aipatKhZP9fbA4AFGAAA5GMpKSmGJOOJJ57I1viff/7ZkGT06tXLoX3o0KGGJGP16tVmmyRjzJgxWdZRunRpo1u3bubyzJkzDUlGZGSkkZGRYbYPHjzYcHV1NZKTk822Bx980GjYsGG2al24cKEhyRg3bpxDe4cOHQybzWYcOXLEbGvYsKHx4IMPZmu91/P29nbYl+XLlxuSjKVLlzqMe+ihhxzqztznmjVrGleuXDHbJ02aZEgyvvnmG8MwDOP8+fOGv7+/0bt3b4f1JSQkGHa7PUv73w0aNMiQZGzYsMFsO3/+vFGmTBkjNDTUSE9PN9slGTExMbfd54sXLxoVK1Y0JBmlS5c2unfvbnz00UdGYmJilrFNmzY1qlataly6dMlsy8jIMCIiIowKFSpk+Tzu5ndgzZo1hiRjzZo1ZlvDhg0NSca8efPMtoMHDxqSDBcXF+OHH34w2zP/7WbOnGm29ezZ0wgKCjLOnDnjsK3o6GjDbrcbFy9edNh25cqVjcuXL5vjpkyZYkgy9uzZY7a1atXKKF26dJb6AQD5FzP2AIB8LTU1VZLk6+ubrfFLliyRJHPGO9OLL74oSXd1LX6fPn0cTgF/9NFHlZ6ermPHjt3R+pYsWSJXV1cNGDAgS62GYWjp0qV3XOvNREZGKjg4WHPnzjXb9u7dq927d9/wOvw+ffrI3d3dXO7Xr5/c3NzMz3nFihVKTk7Ws88+qzNnzpgvV1dX1a1bV2vWrLllPUuWLFGdOnX0yCOPmG0+Pj7q06eP4uPjtX//fqf3sUCBAtq6dauGDRsm6a/T6Hv27KmgoCC98MIL5iUZZ8+e1erVq/X000/r/PnzZu1//PGHoqKidPjwYf3+++9ZPo+c/B3I3N/rzyapWLGi/P39VblyZdWtW9dsz/z5119/lfTXGR9fffWV2rRpI8MwHD7/qKgopaSkaOfOnQ7b6tGjhzw8PBzqv36dAABr4uZ5AIB8LfN66OtPP76VY8eOycXFReXLl3doDwwMlL+//10FsFKlSjksFypUSJJueM15dhw7dkzBwcFZvrTIPM3+bmq9GRcXF3Xq1EnTpk3TxYsXVbBgQc2dO1deXl566qmnsoyvUKGCw7KPj4+CgoLMU+wPHz4sSWrSpMkNt/f369n/7tixYw7hNdP1n0GVKlVuu19/Z7fbNWnSJE2aNEnHjh3TqlWr9Oabb+r999+X3W7XuHHjdOTIERmGoVGjRmnUqFE3XE9SUpJKlChhLuf074AklSxZMss9A+x2u0JCQrK0Xb+t06dPKzk5WTNmzLjpEyGSkpIclnOjfgBA3iPYAwDyNT8/PwUHB2vv3r1Ove9WN1e7nb9ff57J1dX1hu2GxZ4c27VrV73xxhtauHChnn32Wc2bN0+tW7c2g6MzMjIyJP11nX1gYGCWfje3vP9To3Tp0nruuefUrl07lS1bVnPnztW4cePM2ocOHaqoqKgbvvfvXxDlxu/AzdZ5u21l1t+5c2d169bthmMfeughp9YJALCmvP/fFgCA22jdurVmzJihLVu2KDw8/JZjS5curYyMDB0+fNjhBnOJiYlKTk42b6wm/TVbmZyc7PD+K1eu6NSpU3dcqzNfKJQuXVorV67U+fPnHWbtDx48aPbnhipVqqh69eqaO3euSpYsqePHj+u999674djDhw+rcePG5nJaWppOnTqlli1bSpLKlSsnSSpevLgiIyOdrqV06dI6dOhQlvbc+AwKFSqkcuXKmV8SZT4a0N3d/Y5qv5m7+VLJGcWKFZOvr6/S09MtWT8AIOdwjT0AIN8bPny4vL291atXLyUmJmbpP3r0qKZMmSJJZuD8+5283377bUlSq1atzLZy5cpp/fr1DuNmzJhx0xn77PD29s7yZcHNtGzZUunp6Xr//fcd2t955x3ZbDY99thjd1zH7XTp0kXff/+9Jk+erCJFitx0WzNmzNDVq1fN5WnTpunatWvm+KioKPn5+em1115zGJfp+kfB3UjLli21bds2bdmyxWy7cOGCZsyYodDQUIWFhTm9b7t27dKZM2eytB87dkz79+9XxYoVJf31ZUSjRo304Ycf3vDLnNvVfjPO/A7cDVdXV7Vv315fffXVDc9ouZv6U1JS7rY8AMA9xIw9ACDfK1eunObNm6dnnnlGlStXVteuXVWlShVduXJFmzdv1hdffGE+d/7hhx9Wt27dNGPGDCUnJ6thw4batm2bZs+erbZt2zrMPvfq1UvPP/+82rdvr2bNmmnXrl1avny5ihYtese11qxZU9OmTdO4ceNUvnx5FS9e/KbXn7dp00aNGzfWSy+9pPj4eD388MP6/vvv9c0332jQoEHmbHhu6Nixo4YPH64FCxaoX79+DjfIu96VK1fUtGlTPf300zp06JA++OADPfLII3r88ccl/XWpxLRp09SlSxfVqFFD0dHRKlasmI4fP67Fixerfv36Wb64uN7IkSP16aef6rHHHtOAAQNUuHBhzZ49W3Fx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IdauXSubzabk5ORbjuPYg/yIYA/8A9hsNi1cuNChbejQoVq1alXeFAQAN9CoUSMNGjQor8sAgBuKiIjQqVOnZLfbJUmzZs2Sv79/lnHbt29Xnz597nF1wK3dN4+7A+43Pj4+8vHxyesyAMAphmEoPT1dbm78iQLg3vLw8FBgYOBtxxUrVuweVAM4hxl74C40atRIAwYM0PDhw1W4cGEFBgZq7NixZn9ycrJ69eqlYsWKyc/PT02aNNGuXbsc1jFu3DgVL15cvr6+6tWrl0aOHOlwCv327dvVrFkzFS1aVHa7XQ0bNtTOnTvN/tDQUElSu3btZLPZzOXrT8X//vvv5eXlleXUsoEDB6pJkybm8saNG/Xoo4+qQIECCgkJ0YABA3ThwoW7/pwA5H93ezzr3r272rZt67DOQYMGqVGjRmb/unXrNGXKFNlsNtlsNsXHx5unvi5dulQ1a9aUp6enNm7cqKNHj+qJJ55QQECAfHx8VLt2ba1cufIefBIA8rNGjRqpf//+6t+/v+x2u4oWLapRo0Yp8wne586dU9euXVWoUCEVLFhQjz32mA4fPmy+/9ixY2rTpo0KFSokb29vPfjgg1qyZIkkx1Px165dqx49eiglJcU8ZmUeE68/Fb9jx4565plnHGq8evWqihYtqk8++USSlJGRoQkTJqhMmTIqUKCAHn74YX355Ze5/EnhfkOwB+7S7Nmz5e3tra1bt2rSpEl65ZVXtGLFCknSU089paSkJC1dulQ7duxQjRo11LRpU509e1aSNHfuXI0fP16vv/66duzYoVKlSmnatGkO6z9//ry6deumjRs36ocfflCFChXUsmVLnT9/XtJfwV+SZs6cqVOnTpnL12vatKn8/f311VdfmW3p6emaP3++OnXqJEk6evSoWrRoofbt22v37t2aP3++Nm7cqP79++f8hwYgX7qb49ntTJkyReHh4erdu7dOnTqlU6dOKSQkxOwfOXKkJk6cqAMHDuihhx5SWlqaWrZsqVWrVumnn35SixYt1KZNGx0/fjxX9h2AdcyePVtubm7atm2bpkyZorffflv//e9/Jf31JeKPP/6ob7/9Vlu2bJFhGGrZsqWuXr0qSYqJidHly5e1fv167dmzR6+//voNz3CMiIjQ5MmT5efnZx6zhg4dmmVcp06d9N133yktLc1sW758uS5evKh27dpJkiZMmKBPPvlE06dP1759+zR48GB17txZ69aty42PB/crA8Ada9iwofHII484tNWuXdsYMWKEsWHDBsPPz8+4dOmSQ3+5cuWMDz/80DAMw6hbt64RExPj0F+/fn3j4Ycfvuk209PTDV9fX+O7774z2yQZCxYscBg3ZswYh/UMHDjQaNKkibm8fPlyw9PT0zh37pxhGIbRs2dPo0+fPg7r2LBhg+Hi4mL8+eefN60HwD/D3R7PunXrZjzxxBMO/QMHDjQaNmzosI2BAwc6jFmzZo0hyVi4cOFta3zwwQeN9957z1wuXbq08c4779x+5wD8YzRs2NCoXLmykZGRYbaNGDHCqFy5svHLL78YkoxNmzaZfWfOnDEKFChgfP7554ZhGEbVqlWNsWPH3nDdmcejzL+NZs6cadjt9izjrj/2XL161ShatKjxySefmP3PPvus8cwzzxiGYRiXLl0yChYsaGzevNlhHT179jSeffZZp/cfuBlm7IG79NBDDzksBwUFKSkpSbt27VJaWpqKFCliXu/u4+OjuLg4HT16VJJ06NAh1alTx+H9f19OTExU7969VaFCBdntdvn5+SktLc3pWatOnTpp7dq1OnnypKS/zhZo1aqVeVOYXbt2adasWQ61RkVFKSMjQ3FxcU5tC4A13c3x7G7VqlXLYTktLU1Dhw5V5cqV5e/vLx8fHx04cIAZewCqV6+ebDabuRweHq7Dhw9r//79cnNzU926dc2+IkWKqGLFijpw4IAkacCAARo3bpzq16+vMWPGaPfu3XdVi5ubm55++mnNnTtXknThwgV988035hmRR44c0cWLF9WsWTOH4+cnn3ySY8dPQOLmecBdc3d3d1i22WzKyMhQWlqagoKCtHbt2izvudEdVm+mW7du+uOPPzRlyhSVLl1anp6eCg8P15UrV5yqs3bt2ipXrpw+++wz9evXTwsWLNCsWbPM/rS0NPXt21cDBgzI8t5SpUo5tS0A1nQ3xzMXFxfzGtdMmae+Zoe3t7fD8tChQ7VixQq9+eabKl++vAoUKKAOHTo4fewDgOv16tVLUVFRWrx4sb7//ntNmDBBb731ll544YU7XmenTp3UsGFDJSUlacWKFSpQoIBatGghSeYp+osXL1aJEiUc3ufp6XnnOwL8DcEeyCU1atRQQkKC3NzczBva/V3FihW1fft2de3a1Wz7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",
            "text/plain": [
              "<Figure size 1200x600 with 1 Axes>"
            ]
          },
          "metadata": {},
          "output_type": "display_data"
        }
      ],
      "source": [
        "counter = data.airline_sentiment.value_counts()\n",
        "index = [1,2,3]\n",
        "plt.figure(1,figsize=(12,6))\n",
        "plt.bar(index,counter,color=['green','red','blue'])\n",
        "plt.xticks(index,['negative','neutral','positive'],rotation=0)\n",
        "plt.xlabel('Sentiment Type')\n",
        "plt.ylabel('Sentiment Count')\n",
        "plt.title('Count of Type of Sentiment')"
      ]
    },
    {
      "cell_type": "markdown",
      "metadata": {
        "id": "zWDn_qAdJtPR"
      },
      "source": [
        "### **Airline sentiments for each airline**"
      ]
    },
    {
      "cell_type": "code",
      "execution_count": 82,
      "metadata": {
        "colab": {
          "base_uri": "https://localhost:8080/"
        },
        "id": "V6OuAP9RJ4Ev",
        "outputId": "97bc06e9-5c48-48f1-c623-7508db64a982"
      },
      "outputs": [
        {
          "data": {
            "text/plain": [
              "array(['Virgin America', 'United', 'Southwest', 'Delta', 'US Airways',\n",
              "       'American'], dtype=object)"
            ]
          },
          "execution_count": 82,
          "metadata": {},
          "output_type": "execute_result"
        }
      ],
      "source": [
        "#checking differtent airlines we have\n",
        "data['airline'].unique()"
      ]
    },
    {
      "cell_type": "code",
      "execution_count": 83,
      "metadata": {
        "colab": {
          "base_uri": "https://localhost:8080/",
          "height": 1000
        },
        "id": "lP898gTFJJUQ",
        "outputId": "73f0cd5a-1ad7-4fd6-c4a7-5ade81c3a13f"
      },
      "outputs": [
        {
          "name": "stdout",
          "output_type": "stream",
          "text": [
            "Total number of tweets for each airline \n",
            "  airline\n",
            "United            3822\n",
            "US Airways        2913\n",
            "American          2759\n",
            "Southwest         2420\n",
            "Delta             2222\n",
            "Virgin America     504\n",
            "Name: airline_sentiment, dtype: int64\n"
          ]
        },
        {
          "data": {
            "image/png": "iVBORw0KGgoAAAANSUhEUgAAA/gAAAPxCAYAAABO1AZfAAAAOXRFWHRTb2Z0d2FyZQBNYXRwbG90bGliIHZlcnNpb24zLjkuMCwgaHR0cHM6Ly9tYXRwbG90bGliLm9yZy80BEi2AAAACXBIWXMAAA9hAAAPYQGoP6dpAAD56ElEQVR4nOzdeXxMd////+ckZLEkkZKt0kipJfatpJZSrgSp0tKrlloq6BIUpapXq7arWlrqapXLVUrbKO1V3VAEJUpQNKKoC6XRD4nWkhFLEnJ+f/jlfDuSkESSSSaP++12brfOeb/nzPucTJ/Oa85mMQzDEAAAAAAAKNWc7D0AAAAAAABw5yjwAQAAAABwABT4AAAAAAA4AAp8AAAAAAAcAAU+AAAAAAAOgAIfAAAAAAAHQIEPAAAAAIADoMAHAAAAAMABUOADAAAAAOAAKPBR5K5du6YXX3xRgYGBcnJyUs+ePe09pALbvHmzLBaLNm/eXKyfu3btWjVp0kRubm6yWCy6cOFCsX5+YbFYLJo8ebK9hwE4JLL2zpWErB08eLBq1KhRLJ+1ZMkSWSwWnThxolg+Dygs5N2dKwl5V1SKM0dLIgr8YnLs2DE9/fTTuvfee+Xm5iYPDw+1adNGc+fO1ZUrV+w9PEnS+++/ryVLlhT6chcvXqxZs2apd+/eWrp0qcaMGZNr3w4dOshisei+++7LsT0mJkYWi0UWi0X//e9/C32sJdHZs2f197//Xe7u7po3b54+/vhjVaxYMce+kydPlsVi0Z9//plje4MGDdShQwebeX/88Yeef/551a1bV+7u7vLx8dH999+vCRMmKDU1Nc/jfP/992WxWNSqVas8vwcobGQtWVtQRZ21BXX58mVNnjy52Hf+UfKRd+RdQeUn7/6Kfb3SoZy9B1AWrF69Wo8//rhcXV01cOBANWjQQOnp6frhhx80fvx4HThwQAsXLrT3MPX++++ratWqGjx4cKEud9OmTbr77rs1Z86cPPV3c3PT0aNHtWvXLt1///02bdHR0XJzc9PVq1cLdYwl2Y8//qiLFy9q2rRp6ty5c6Eu+9y5c2rRooWsVquGDBmiunXr6uzZs0pISND8+fP17LPPqlKlSnlaVnR0tGrUqKFdu3bp6NGjqlWrVrY+V65cUblyxA6KBllL1t6Josza/PjPf/6jzMxM8/Xly5c1ZcoUSSq0Hw1Q+pF35N2dKGje5WVfryS4OUfLGva0i9jx48fVp08fBQUFadOmTfL39zfboqKidPToUa1evdqOIyx6Z86ckZeXV57716xZU9euXdOnn35qE8JXr17Vl19+qYiICH3xxRdFMNKS6cyZM5KUr22YV4sWLVJiYqK2bdumBx54wKbNarXKxcUlT8s5fvy4tm/frpUrV+rpp59WdHS0XnvttWz93NzcbrusS5cu5elXZOCvyFqy9k4VZdbmR/ny5e36+Sj5yDvy7k4VJO/yuq9nT1n7kGU9RzlFv4jNnDlTqampWrRokU0AZ6lVq5aef/558/W1a9c0bdo01axZU66urqpRo4ZefvllpaWl2bwvt2uZa9SoYfMradb1ddu2bdPYsWNVrVo1VaxYUY8++qj++OMPm/cdOHBAW7ZsMU9Tut2RgkuXLumFF15QYGCgXF1dVadOHb311lsyDEOSdOLECVksFn3//fc6cOCAudy8nGbYt29frVixwubXt2+//VaXL1/W3//+9xzf89NPP6lr167y8PBQpUqV1KlTJ+3YsSNbv19//VWPP/64vL29VaFCBbVu3TrHfwh///139ezZUxUrVpSPj4/GjBmT7e8gSUeOHFGvXr3k5+cnNzc3Va9eXX369FFKSspt1/Pzzz9X8+bN5e7urqpVq+rJJ5/U//3f/5ntHTp00KBBgyRJLVu2lMViKdRfwY8dOyZnZ2e1bt06W5uHh0eeCnLpxi+6VapUUUREhHr37q3o6Ogc+938vc06zfXgwYPq16+fqlSporZt2+qbb76RxWJRQkKC2feLL76QxWLRY489ZrPMevXq6YknnjBff/jhh3rooYfk4+MjV1dXhYSEaP78+TbvGTRokKpWraqMjIxsYwwLC1OdOnXM1zExMWrbtq28vLxUqVIl1alTRy+//HKetguKD1lL1t6KvbM26xrbzz77TP/85z9VvXp1ubm5qVOnTjp69KhN379eO3rixAlVq1ZNkjRlyhTzb/vX7+Qvv/yi3r17y9vbW25ubmrRooW++eabbGM4cOCAHnroIbm7u6t69eqaPn16mT7CVZqRd+TdrRRV3uVlXy/r7/PWW29p3rx5uvfee1WhQgWFhYXp5MmTMgxD06ZNU/Xq1eXu7q4ePXro3Llz2Zbz3XffqV27dqpYsaIqV66siIgIHThwwKbP4MGDValSJR07dkzdunVT5cqV1b9/f7Pt5mvwMzMzNXfuXDVs2FBubm6qVq2aunTpot27d5t98rIPKd34bj/88MP64YcfdP/998vNzU333nuvPvroo9tux2JhoEjdfffdxr333pvn/oMGDTIkGb179zbmzZtnDBw40JBk9OzZ06afJOO1117L9v6goCBj0KBB5usPP/zQkGQ0bdrUeOihh4x3333XeOGFFwxnZ2fj73//u9nvyy+/NKpXr27UrVvX+Pjjj42PP/7YWL9+fa7jzMzMNB566CHDYrEYQ4cONd577z2je/fuhiRj9OjRhmEYRmpqqvHxxx8bdevWNapXr24uNykpKdflPvjgg0b9+vWN//3vf4YkY+PGjWZbz549jfDwcOP77783JBmff/652fbzzz8bFStWNPz9/Y1p06YZb7zxhhEcHGy4uroaO3bsMPslJSUZvr6+RuXKlY1//OMfxuzZs43GjRsbTk5OxsqVK81+ly9fNmrXrm24ubkZL774ovHOO+8YzZs3Nxo1amRIMr7//nvDMAwjLS3NCA4ONgICAozp06cbH3zwgTFlyhSjZcuWxokTJ3Jdz7/+bVq2bGnMmTPHeOmllwx3d3ejRo0axvnz5w3DMIz169cbw4cPNyQZU6dONT7++GNj+/btuS7ztddeMyQZf/zxR47t9evXNx588EHz9euvv25IMpYsWXLLsd5O3bp1jcjISMMwDCM2NtaQZOzatStbv5u/t1njDQkJMXr06GG8//77xrx584yzZ88aFovFePfdd82+zz//vOHk5GRUq1bNnHfmzBlDkvHee++Z81q2bGkMHjzYmDNnjvHuu+8aYWFh2frExMQYkoxvv/3WZnynT582nJ2djalTpxqGceN75eLiYrRo0cKYO3eusWDBAmPcuHFG+/bt72h7ofCRtWRtbkpC1mZty6ZNmxrNmzc35syZY0yePNmoUKGCcf/999u8d9CgQUZQUJBhGDf+tvPnzzckGY8++qj5t923b5/59/D09DRCQkKMN99803jvvfeM9u3bGxaLxWY7nz592qhWrZpRpUoVY/LkycasWbOM++67z9zOx48fv+U2RMlC3pF3uSmKvMuSl32948ePG5KMJk2aGCEhIcbs2bONV155xXBxcTFat25tvPzyy8YDDzxg/Otf/zJGjRplWCwW46mnnrJZxkcffWRYLBajS5cuxrvvvmu8+eabRo0aNQwvLy+brBo0aJDh6upq1KxZ0xg0aJCxYMEC46OPPjLbsnI0y+DBgw1JRteuXY133nnHeOutt4wePXrY7GvmZR/SMG78P1GnTh3D19fXePnll4333nvPaNasmWGxWIyff/75ttuyqFHgF6GUlBRDktGjR4889Y+PjzckGUOHDrWZP27cOEOSsWnTJnNefkO4c+fORmZmpjl/zJgxhrOzs3HhwgVz3s07JLfy1VdfGZKM6dOn28zv3bu3YbFYjKNHj5rzsoI1L/7at0WLFmaQnD9/3nBxcTGWLl2aYwj37NnTcHFxMY4dO2bOO3XqlFG5cmWbYmz06NGGJGPr1q3mvIsXLxrBwcFGjRo1jOvXrxuGYRjvvPOOIcn47LPPzH6XLl0yatWqZRPCP/30U7ax5EV6errh4+NjNGjQwLhy5Yo5f9WqVYYkY9KkSea8rL/hjz/+eNvl5nenMykpyahWrZohyahbt67xzDPPGMuWLbP5XtzO7t27DUlGTEyMYRg3/oGuXr268fzzz2frm1uB37dv3xzH+tcdhWbNmhmPP/64Ick4dOiQYRiGsXLlSkOSubNrGDf+Ab1ZeHi4zc7Q9evXjerVqxtPPPGETb/Zs2cbFovF+PXXXw3DMIw5c+bccnuiZCBrbyBrsyspWZu1LevVq2ekpaWZ8+fOnWtIMvbv32/Ou3nH9I8//sj1e9ipUyejYcOGxtWrV815mZmZxgMPPGDcd9995rysv8fOnTvNeWfOnDE8PT0p8EsZ8u4G8i67oso7w8j7vl5WgV+tWjWb78HEiRMNSUbjxo2NjIwMc37fvn0NFxcXM8MuXrxoeHl5GcOGDbNZblJSkuHp6WkzP+uHq5deeinbeG/O0U2bNhmSjFGjRmXr+9fvcF72IQ3jxv8TkozY2Fhz3pkzZwxXV1fjhRdeyLaM4sYp+kXIarVKkipXrpyn/mvWrJEkjR071mb+Cy+8IEl3dD3V8OHDZbFYzNft2rXT9evX9dtvvxVoeWvWrJGzs7NGjRqVbayGYei7774r8Fiz9OvXTytXrlR6err++9//ytnZWY8++mi2ftevX9f69evVs2dP3XvvveZ8f39/9evXTz/88IP5t1izZo3uv/9+tW3b1uxXqVIlDR8+XCdOnNDBgwfNfv7+/urdu7fZr0KFCho+fLjNZ3t6ekqS1q1bp8uXL+d53Xbv3q0zZ87oueeeszkNPiIiQnXr1i22a+d8fX21b98+PfPMMzp//rwWLFigfv36ycfHR9OmTTNPibuV6Oho+fr6qmPHjpJunOL3xBNPaPny5bp+/XqexvHMM89km9euXTtt3bpVknTx4kXt27dPw4cPV9WqVc35W7dulZeXlxo0aGC+z93d3fzvlJQU/fnnn3rwwQf166+/mqe2OTk5qX///vrmm2908eJFm3V54IEHFBwcLOn/XZv29ddfcyprCUbW3hmytvg89dRTNvc2adeunaQbp/fm17lz57Rp0yb9/e9/18WLF/Xnn3/qzz//1NmzZxUeHq4jR46Yp+WuWbNGrVu3trn2uFq1aubprCg9yLs7Q94VTH739R5//HFzPSSZd91/8sknbW623KpVK6Wnp5tZFRMTowsXLqhv375mpv35559ydnZWq1at9P3332f7rGefffa248+6zDOnewb89Tucl33ILCEhIWaGSzcytU6dOgXK88JGgV+EPDw8JMmmgLiV3377TU5OTtnuSOnn5ycvL68CB6Yk3XPPPTavq1SpIkk6f/58gZb322+/KSAgINs/MPXq1TPb71TWtUbfffedoqOj9fDDD+f4D9off/yhy5cv21w3/dfxZGZm6uTJk+a4cuv313H/9ttvqlWrls3/9JKyvTc4OFhjx47VBx98oKpVqyo8PFzz5s277TVSWZ+T01jq1q1bKNsvNzevk7+/v+bPn6/Tp0/r8OHD+te//qVq1app0qRJWrRo0S2Xdf36dS1fvlwdO3bU8ePHdfToUR09elStWrVScnKyNm7cmKcxZRXUf9WuXTudPn1aR48e1fbt22WxWBQaGmpT+G/dulVt2rSRk9P/i7Jt27apc+fOqlixory8vFStWjXzmvm//l0GDhyoK1eu6Msvv5QkHT58WHv27NGAAQPMPk888YTatGmjoUOHytfXV3369NFnn31GsV/CkLV3hqwtGjevk1S434+jR4/KMAy9+uqrqlatms2UtRObdSOt3377LcdHhOW0XVCykXd3hrzLv4Ls69383cgq9gMDA3Ocn/WdOXLkiCTpoYceypZr69evNzMtS7ly5VS9evXbrsOxY8cUEBAgb2/vW/bL6z5kTuso3fh/oKDf/8JEgV+EPDw8FBAQoJ9//jlf78tppyCvcjti6uzsnOP8vByhtRd/f3916NBBb7/9tmJjY9WvXz97DylHb7/9thISEvTyyy/rypUrGjVqlOrXr6/ff/+92MeS9Yttbs+/vXz5cq43zrNYLKpdu7ZGjhyp2NhYOTk55XqzvCybNm3S6dOntXz5ct13333mlHWzmtu9P8tffzHNkvVLeGxsrLZu3apmzZqpYsWKZoGfmpqqn376yebX02PHjqlTp076888/NXv2bK1evVoxMTHm83H/WpiHhISoefPm+uSTTyRJn3zyiVxcXGxutOPu7q7Y2Fht2LBBAwYMUEJCgp544gn97W9/y/PZCSh6ZO2dIWvzr6BZW5jfj6w8GzdunGJiYnKcSuojrFBw5N2dIe/yryD7erl9N273ncnKtY8//jjHTPv6669t3ufq6mpzkOdO5GcfMi/rYk8U+EXs4Ycf1rFjxxQXF3fbvkFBQcrMzDR/vcqSnJysCxcuKCgoyJxXpUoVXbhwwaZfenq6Tp8+XeCx5if8g4KCdOrUqWy/IP/yyy9me2Ho16+ftm7dKg8PD3Xr1i3HPtWqVVOFChV0+PDhbG2//PKLnJyczF8Mg4KCcu3313EHBQXp2LFj2f4nzem9ktSwYUO98sorZjH6f//3f1qwYEGu65X1OTkt7/DhwwXefrda7uXLl3Xy5Mk8Lfvee+9VlSpVbvt9io6Olo+Pjz7//PNsU9++ffXll1/mugN8O/fcc4/uuecebd26VVu3bjUL+fbt2+vEiRP6/PPPdf36dbVv3958z7fffqu0tDR98803evrpp9WtWzd17tw5xx8QpBtH8bP+4Vq2bJkiIiLMIxBZnJyc1KlTJ82ePVsHDx7UP//5T23atCnH08RgP2TtnSFr86ewsjYvcvu+ZJ02XL58eXXu3DnHKevIZFBQULbve27jR8lH3t0Z8i5/inJf72Y1a9aUJPn4+OSYabd7CsOtlnvq1Kkc79ifJb/7kCUZBX4Re/HFF1WxYkUNHTpUycnJ2dqPHTumuXPnSpIZMu+8845Nn9mzZ0u6cQ1Nlpo1ayo2Ntam38KFC+/oqGLFihWzBXtuunXrpuvXr+u9996zmT9nzhxZLBZ17dq1wOP4q969e+u1117T+++/n+sz2Z2dnRUWFqavv/5aJ06cMOcnJydr2bJlatu2rXlKW7du3bRr1y6bfxQvXbqkhQsXqkaNGgoJCTH7nTp1Sv/973/NfpcvX9bChQttPttqteratWs28xo2bCgnJ6ccH3uSpUWLFvLx8dGCBQts+n333Xc6dOiQzd86Pzp16iQXFxfNnz8/2y+NCxcu1LVr12z+Njt37tSlS5eyLWfXrl06e/bsLU/fvHLlilauXKmHH35YvXv3zjaNGDFCFy9ezPFxTXnVrl07bdq0Sbt27TIL/CZNmqhy5cp644035O7urubNm5v9s35N/es/nikpKfrwww9zXH7fvn1lsVj0/PPP69dff9WTTz5p057TPwRNmjSRpFv+fVH8yNo7Q9bmT36z9k5UqFBBkrJ9Z3x8fNShQwf9+9//zrEA++vjyrp166YdO3Zo165dNu15PcsKJQt5d2fIu7wrjn29vwoPD5eHh4def/31HB9l/Ndcy49evXrJMAxNmTIlW1vWPmN+9yFLsnK374I7UbNmTS1btkxPPPGE6tWrp4EDB6pBgwZKT0/X9u3b9fnnn5vPnmzcuLEGDRqkhQsX6sKFC3rwwQe1a9cuLV26VD179jRvbCFJQ4cO1TPPPKNevXrpb3/7m/bt26d169apatWqBR5r8+bNNX/+fE2fPl21atWSj4+PHnrooRz7du/eXR07dtQ//vEPnThxQo0bN9b69ev19ddfa/To0eYvcHfK09Mzx2ey3mz69Onm88qfe+45lStXTv/+97+VlpammTNnmv1eeuklffrpp+ratatGjRolb29vLV26VMePH9cXX3xhnuYzbNgwvffeexo4cKD27Nkjf39/ffzxx+aOVpZNmzZpxIgRevzxx1W7dm1du3ZNH3/8sZydndWrV69cx1u+fHm9+eabeuqpp/Tggw+qb9++Sk5O1ty5c1WjRg3zdKD88vHx0aRJk/TKK6+offv2euSRR1ShQgVt375dn376qcLCwtS9e3ez/8cff6zo6Gg9+uijat68uVxcXHTo0CEtXrxYbm5ut3zee9YN6h555JEc21u3bq1q1aopOjra5jn1+dGuXTtFR0fLYrGYp+w7OzvrgQce0Lp169ShQwebf5zDwsLk4uKi7t276+mnn1Zqaqr+85//yMfHJ8cd4KxnoH7++efy8vLK9o/f1KlTFRsbq4iICAUFBenMmTN6//33Vb16dZub6cD+yNo7Q9bmT36z9k64u7srJCREK1asUO3ateXt7a0GDRqoQYMGmjdvntq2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vXvN9ho1akiSHn30UVksFvP1X0+vWr9+vdzc3LKd2vL888/roYceMl//8MMPateundzd3RUYGKhRo0bp0qVLd7ydisKdbvvBgwerZ8+eNsscPXq0OnToYLZv2bJFc+fOlcVikcVi0YkTJ8zThL777js1b95crq6u+uGHH3Ts2DH16NFDvr6+qlSpklq2bKkNGzYUw5YoXB06dNCIESM0YsQIeXp6qmrVqnr11VeV9RTO8+fPa+DAgapSpYoqVKigrl276siRI+b7f/vtN3Xv3l1VqlRRxYoVVb9+fa1Zs0aS7SlWmzdv1lNPPaWUlBRz+2b9/f56ilW/fv30xBNP2IwxIyNDVatW1UcffSRJyszM1IwZMxQcHCx3d3c1btxY//3vf4t4S+F2yEf7IR+LBvmIwkRG2gf5WDTIx6JBgW8nS5cuVcWKFbVz507NnDlTU6dOVUxMjCTp8ccf15kzZ/Tdd99pz549atasmTp16qRz585JkqKjo/XPf/5Tb775pvbs2aN77rlH8+fPt1n+xYsXNWjQIP3www/asWOH7rvvPnXr1k0XL16UdCO8JenDDz/U6dOnzdd/1alTJ3l5eemLL74w512/fl0rVqxQ//79JUnHjh1Tly5d1KtXLyUkJGjFihX64YcfNGLEiMLfaIXkTrb97cydO1ehoaEaNmyYTp8+rdOnTyswMNBsf+mll/TGG2/o0KFDatSokVJTU9WtWzdt3LhRP/30k7p06aLu3bsrMTGxSNa9KC1dulTlypXTrl27NHfuXM2ePVsffPCBpBv/cO3evVvffPON4uLiZBiGunXrpoyMDElSVFSU0tLSFBsbq/379+vNN9/M8SjAAw88oHfeeUceHh7m9h03bly2fv3799e3336r1NRUc966det0+fJlPfroo5KkGTNm6KOPPtKCBQt04MABjRkzRk8++aS2bNlSFJsH+UA+2g/5WDTIRxQmMtI+yMeiQT4WAQPF7sEHHzTatm1rM69ly5bGhAkTjK1btxoeHh7G1atXbdpr1qxp/Pvf/zYMwzBatWplREVF2bS3adPGaNy4ca6fef36daNy5crGt99+a86TZHz55Zc2/V577TWb5Tz//PPGQw89ZL5et26d4erqapw/f94wDMOIjIw0hg8fbrOMrVu3Gk5OTsaVK1dyHY+93Om2HzRokNGjRw+b9ueff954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yitmwYIFZsCAAcbDw8MMHz7c2SEaY4xp3Lix6dy5s92ne++995patWoVaWznzp2Nt7e3kWS2bduWr3/IkCHW/vfee8/eoV7Vl19+aSSZL7/8sszm+dlnnxlJJikp6apjv/76a+Pp6WluuOEG8+yzz5pXX33VTJ482XTr1s3UrVvXoXG+9957ha6biIgI06tXL4fO31569eplIiIinB0GSoGcS84tjeLk3CVLlhhJZurUqeatt94yb7zxhnn++edNt27djMViMREREea7774rURwFLTv5qeIgD5GHSqOoeWjFihVGklm2bFmB/ZmZmaZKlSqmd+/exhhjLl26ZP744w+Tm5tr13gvXrxoLly4YNdp5hk0aJCpU6dOkfOys2RnZ5s//vjDafOvVObfKFzDjhw5ogEDBigiIkIbNmxQaGiotS8uLk6HDh3SJ5984sQIHe/UqVMKCAgo8vi6devq0qVLeuedd3TzzTdb2y9cuKAPPvhAvXr10vvvv++ASMunU6dOSVKR1uFzzz0nf39/7dixI9/4vOkAroycS84treLk3Dw9evRQ69atre/j4+O1YcMG3XHHHbrzzju1f/9++fj42DtUlFPkIfJQaRU1D915553y9fXV8uXLNXjw4Hz9H374oTIzMxUbGytJcnd3l7u7+xWnaYzRhQsXipWzPDw8ijy2ODIzM/Xhhx8qISFBS5YsUWJioqKjox0yr5LKzMxUlSpVVKlSJVWq5MQy22lfLVyDHn74YSPJfP3110Uan52dbaZOnWquv/564+npaSIiIkx8fHy+b8Ukmaeffjrf5yMiIsyQIUOs7/OOLmzZssWMHTvW1KhRw1SuXNn07dvXnDp1yuZzkmxeV/tGNyMjw4wbN85cd911xtPT09x4441m1qxZ1m8Fjxw5km+auso3oJ07dzaNGzc2U6ZMMaGhoSYnJ8fa9+6775pKlSqZlStXFvgt7u7du0337t2Nr6+vqVKlirnttttMcnJyvnkcPnzY9O/f31SrVs34+PiYtm3bmjVr1uQbd/z4cdOnTx9TuXJlU7NmTTNmzBizdu3afMvw008/mbvvvtsEBwcbLy8vU6tWLXPvvfeas2fPXnH95S1Ty5Ytjbe3t6levbqJjY01v/zyi836uHz9/fXne7n69eubLl26XHW+xth3W8vbzgr7Wecdwd+8ebNp06aN8fLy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rF271ubzs2fPNpLM6tWrrW1//PGHadCgQZEL/OrVq5vTp09b2z/88EMjyXz88cdXXa7U1FRTqVIl8+qrr1rb2rVrV+DvliTj5eVls1z/+te/jCQTEhJi0tPTre3x8fE266A4+5F5RfzAgQPzxXB5gX/w4EHj5uZm7rrrLpuzUvLm+df5XO6hhx4ylStXLtZ9DbiLfhlJT0+XJPn6+hZp/KeffipJGjdunE37P/7xD0kq1fVaI0aMsHl0Q8eOHZWTk6Off/65RNP79NNP5e7urtGjR+eL1Rijzz77rMSx5hk0aJBWrVqlixcv6t///rfc3d1111135RuXk5OjdevWqW/fvrr++uut7aGhoRo0aJC2bNli/Vl8+umnuvnmm9WhQwfruKpVq2rEiBE6evSofvzxR+u40NBQ9e/f3zqucuXKGjFihM28/f39JUmff/65zp8/X+Rl27lzp06dOqVHH31U3t7e1vZevXqpQYMGJf5Z33777UpOTtadd96p7777TjNnzlRMTIxq1aqljz76yDrOkdtaYRo1aqSOHTta39esWVP169fXf//7X2tbx44dlZqaqgMHDkiSNm/erE6dOqljx47avHmzJGnLli0yxlintWfPHh08eFCDBg3S77//rv/973/63//+p8zMTHXt2lWbNm2y3nU1ICBA27Zt04kTJ+y+fHA+cm7pkHMdo2rVqtY7XJ8+fVobNmzQPffco3Pnzlnz1e+//66YmBgdPHhQv/76a7Hn4e7uLk9PT0lSbm6uTp8+rUuXLql169bavXu3XZcHV0YeKh3yUPG5u7trwIABSk5OtnmS0fLlyxUcHKyuXbtedRqRkZGKiYmxaVu7dq1q1aqlO++809rm7e2t4cOHFzm2e++9V9WqVbO+z9t3++u+X2FWrFghNzc39evXz9o2cOBAffbZZzpz5ky+8V27drV5VF/btm0lSf369bP5fcxrz4uhOPuReR5++OGrxr969Wrl5uZq8uTJcnOzLb//+nv513sd5P1d6Nixo86fP6///Oc/V51PHgr8MuLn5ydJRX5Mzs8//yw3NzfdcMMNNu0hISEKCAgocUKWpNq1a9u8z/tlK+gXpCh+/vlnhYWF5fsD1rBhQ2t/aQ0YMEBpaWn67LPPlJiYqDvuuKPAP5i//fabzp8/r/r16+fra9iwoXJzc3X8+HFrXIWN+2vcP//8s2644YZ8z7O8/LORkZEaN26cXnvtNdWoUUMxMTFauHCh0tLSrrhsefMpKJYGDRqUav21adNGq1at0pkzZ7R9+3bFx8fr3Llz6t+/v/WPmCO3tcJcvg1Kf26Hf90G8xL/5s2blZmZqW+//VYdO3ZUp06drAX+5s2b5efnp2bNmkmSDh48KEkaMmSIatasafN67bXXlJWVZf15zJw5Uz/88IPCw8N18803a8qUKUX6I4OKgZxbOuRcx8jIyLCux0OHDskYo0mTJuXLV08//bSkkt8QddmyZWratKm8vb1VvXp11axZU5988slV1w3sizxUOuShksm7id7y5cslSb/88os2b96sAQMGXPWmetKfy1RQvHXr1s23Pi7fVq+kNNvg22+/rZtvvlm///67Dh06pEOHDqlFixa6ePGi3nvvvavOK++LmPDw8ALb82Iozn5knoLW1+UOHz4sNzc3NWrU6Irj9u3bp7vuukv+/v7y8/NTzZo19fe//12SipW/uYt+GfHz81NYWJh++OGHYn3u8l+k4sjJySmwvbBfbmNMieflaKGhoerSpYtmz56tr7/+utzePXX27Nm6//779eGHH2rdunUaPXq0EhIS9M033+i6665zWlyenp5q06aN2rRpoxtvvFEPPPCA3nvvPetOpOSYba0wRdkGw8LCFBkZqU2bNqlOnToyxigqKko1a9bUY489pp9//lmbN29Wu3btrN+G5n2rOmvWLDVv3rzAeVStWlWSdM8996hjx4764IMPtG7dOs2aNUszZszQqlWr1KNHj2ItD8ofcm7pkHPt75dfflFaWpp1hzgvXz3++OP5jpblKc7Oc563335b999/v/r27asnnnhCQUFBcnd3V0JCgg4fPlzyBUCxkYdKhzxUMq1atVKDBg30zjvv6KmnntI777wjY4y18L8aRz3lo6Tb4MGDB7Vjxw5JUr169fL1JyYm5juzorB5XS2G4uxH5rHX+jp79qw6d+4sPz8/TZ06VXXr1pW3t7d2796tCRMm5Dtz4Eo4gl+G7rjjDh0+fFjJyclXHRsREaHc3FzrN0l5UlNTdfbsWUVERFjbqlWrprNnz9qMu3jxok6ePFniWIvzxyUiIkInTpzI9w113qkkf421NAYNGmQ9YtuzZ88Cx9SsWVOVK1e2ntZ9eTxubm7Wb+8iIiIKHffXuCMiInT48OF8Caigz0pSkyZNNHHiRG3atEmbN2/Wr7/+qsWLFxe6XHnzKWh6Bw4csNv6y5P3+Ka87cMR21ppdk7+Ku90/M2bN6t58+by9fVVs2bN5O/vr7Vr12r37t3q1KmTdXzdunUl/blTFR0dXeDrr49vCQ0N1aOPPqrVq1fryJEjql69up577jm7Lwecg5xbOuRc+3rrrbckyVrM551K7OHhUWi+utKp3YVtM//+9791/fXXa9WqVbrvvvsUExOj6OhoXbhwwc5LhKIgD5UOeahkYmNj9cMPP2jv3r1avny56tWrpzZt2pR4eoWtj0OHDpUqzqJITEyUh4eHVqxYoffee8/m9dhjj2nz5s06duyYXeZV3P3I4kw3NzfXevZsQb766iv9/vvvWrp0qR577DHdcccdio6Otrmsoago8MvQ+PHjVaVKFT344INKTU3N13/48GG99NJLkmRNYnPnzrUZM2fOHEl/XqOTp27dutq0aZPNuFdeeaXYR1X/qkqVKvn+cBSmZ8+eysnJ0YIFC2zaX3zxRVksFrsdDe3fv7+efvppvfzyy9brCy/n7u6ubt266cMPP7S59ig1NVXLly9Xhw4drKfM9ezZU9u3b7f5o5uZmalXXnlFderUsZ5G07NnT504cUL//ve/rePOnz+vV155xWbe6enpunTpkk1bkyZN5ObmpqysrEKXq3Xr1goKCtLixYttxn322Wfav3+/zc+6OL788ssCvxXNu8Yv77QwR2xrVapUkaQib0OF6dixo44ePaqVK1daT9l3c3NTu3btNGfOHGVnZ9tcy9+qVSvVrVtXL7zwgjIyMvJN77fffpP05xGOy091CgoKUlhYmM3PoEqVKpzSWoGRc0uHnGs/GzZs0LPPPqvIyEjrUbSgoCB16dJF//rXvwosyvLyVWEKy095R6j+mv+3bdtWpAIT9kceKh3yUMnk5ZnJkydrz549RT56X5iYmBj9+uuvNvdwunDhgl599dVSTbcoEhMT1bFjR917773q37+/zeuJJ56QJL3zzjt2mVdR9yOLq2/fvnJzc9PUqVPzHYnPy9UF5e6LFy/q5ZdfLvb8OEW/DNWtW1fLly/Xvffeq4YNG2rw4MG66aabdPHiRW3dulXvvfee7r//fklSs2bNNGTIEL3yyivWUza2b9+uZcuWqW/fvrr11lut033wwQf18MMPq1+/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Uv369VWtWrUyWhoAsL93331XiYmJWr58uXbv3q1ly5bphRde0LJlyxw6Xy5jAlDeXelGznm8vLwUEhJiff11v5DLlwBUVE4t8DMyMrRnzx7t2bNH0p+nk+7Zs0fHjh2TxWLRmDFjNG3aNH300Uf6/vvvNXjwYIWFhalv376SpIYNG6p79+4aPny4tm/frq+//lojR47UgAEDFBYWJkkaNGiQPD09NWzYMO3bt08rV67USy+9pHHjxjlpqQHAPp544gnrUfwmTZrovvvu09ixY5WQkCDJfmdCXY7LmAC4gq+++kpBQUGqX7++HnnkEf3+++/WvpJcviRxCRMA53Nqgb9z5061aNFCLVq0kCSNGzdOLVq00OTJkyVJ48eP16hRozRixAi1adNGGRkZWrt2rby9va3TSExMVIMGDdS1a1f17NlTHTp0sHnGvb+/v9atW6cjR46oVatW+sc//qHJkydzihWACu/8+fNyc7NN4+7u7srNzZVkvzOhAMDVdO/eXW+++abWr1+vGTNmaOPGjerRo4dycnIklezyJYlLmAA4XyVnzrxLly42z2u+nMVi0dSpUzV16tRCxwQGBmr58uVXnE/Tpk21efPmEscJAOVR79699dxzz6l27dpq3Lixvv32W82ZM0dDhw6VJJszoerVq6fIyEhNmjSp0DOhFi9erOzs7HxnQgGAqxkwYID1/02aNFHTpk1Vt25dffXVV+ratWuJpxsfH29zlmh6ejpFPoAy5dQCHwBQcvPnz9ekSZP06KOP6tSpUwoLC9NDDz1kPQtK+vNMqMzMTI0YMUJnz55Vhw4dCjwTauTIkeratavc3NzUr18/zZs3zxmLBABOcf3116tGjRo6dOiQunbtWqLLl6Q/L2Hy8vJydLgAUCgKfACooHx9fTV37lzNnTu30DH2OhMKAFzZL7/8ot9//12hoaGSbC9fatWqlSQuXwJQMVDgAwAAwKVkZGTo0KFD1vd5N3IODAxUYGCgnnnmGfXr108hISE6fPiwxo8frxtuuEExMTGSuHwJQMVVbh+TBwAAAJTElW7k7O7urr179+rOO+/UjTfeqGHDhqlVq1bavHmzzen1V7uRMwCURxzBBwAAgEu52o2cP//886tOg8uXAFREHMEHAAAAAMAFUOADAAAAAOACKPABAAAAAHABFPgAAAAAALgACnwAAAAAAFwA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y8tLAwcOVFJSkn788Uc1btxYjz76qOrUqaOMjAxHxQgA5R75EQBKp3///uRQACilYhX4Nh90c5PFYpExRjk5OfaMCQAqNPIjAJQcORQASq5YBX5WVpbeeecd3X777brxxhv1/fffa8GCBTp27JiqVq3qqBgBoNxzdn6cPn26LBaLxowZY227cOGC4uLiVL16dVWtWlX9+vVTamqqzeeOHTumXr16qXLlygoKCtITTzzBDQEBOMW///1v9jEBoJSKfJO9Rx99VCtWrFB4eLiGDh2qd955RzVq1HBkbABQITg7P+7YsUP/+te/1LRpU5v2sWPH6pNPPtF7770nf39/jRw5Unfffbe+/vprSVJOTo569eqlkJAQbd26VSdPntTgwYPl4eGh559/vsziB3BtGzdunCTpxRdf1IMPPsg+JgCUgsUU8e4lbm5uql27tlq0aCGLxVLouFWrVtktuPIi7+7XaWlp8vPzK/oHr7Cernl2ummO5RnWcWHM06Vfx2zChfvrJlyU/Jidna01a9YUP49cRUZGhlq2bKmXX35Z06ZNU/PmzTV37lylpaWpZs2aWr58ufr37y9J+s9//qOGDRsqOTlZt9xyiz777DPdcccdOnHihIKDgyVJixcv1oQJE/Tbb7/J09OzSDGUKEeycRWO/Ohw9siPEpvxlRRnM3Zzc5MxRnfccYc8PDwKHWfvfcw6dero559/ztf+6KOPauHCherSpYs2btxo0/fQQw9p8eLFRZ4H+dHOyI8OR350vOJsxiXJIUU+gj948OArFvYAcK0qSn7Mzs52yLzj4uLUq1cvRUdHa9q0adb2Xbt2KTs7W9HR0da2Bg0aqHbt2tYCPzk5WU2aNLEW95IUExOjRx55RPv27VOLFi0KnGdWVpaysrKs79PT0x2wZACuFQMHDtTy5cvl7+9/xQLf3nbs2GFzjf8PP/yg22+/XX/729+sbcOHD9fUqVOt7ytXrlxm8QFASRS5wF+6dKkDwwCAiqso+TE9PV2JiYl2ne+KFSu0e/du7dixI19fSkqKPD09FRAQYNMeHByslJQU65i/Fvd5/Xl9hUlISNAzzzxTyugB4E+LFi3S8uXL9fLLL9v1DKerqVmzps376dOnq27duurcubO1rXLlygoJCSmzmACgtEp8F30AgPMcP35cjz32mBITE+Xt7V2m846Pj1daWpr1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f//7n3JychQcHGzTHhwcrP/85z/5xickJOiZZ57J1x4eHu6wGK85/v7OjsDl+U9nHTtSSTfhc+fOyb8cbf/FzY8SOdLhytH24arIj45Xks2Y/IirKkfbh6siPzqeo/PjNVHgF1d8fLzGjRtnfZ+bm6vTp0+revXqslgsToysZNLT0xUeHq7jx4/Lz8/P2eG4JNax41X0dWyM0blz5xQWFubsUEqNHIniYP06XkVfx+TH8quib1sVAevYsSr6+i1JfrwmCvwaNWrI3d1dqampNu2pqakKCQnJN97Ly0teXl42bQEBAY4MsUz4+flVyA27ImEdO15FXsfl6chUnuLmR4kciZJh/TpeRV7H5MfyrSJvWxUF69ixKvL6LW5+vCZusufp6alWrVpp/fr11rbc3FytX79eUVFRTowMAJyL/AgABSM/AqiIrokj+JI0btw4DRkyRK1bt9bNN9+suXPnKjMzUw888ICzQwMApyI/AkDByI8AKpprpsC/99579dtvv2ny5MlKSUlR8+bNtXbt2nw3TnFFXl5eevrpp/OdMgb7YR07HuvYca7l/CixbTka69fxWMeOQ35k23I01rFjXYvr12LK2zNJAAAAAABAsV0T1+ADAAAAAODqKPABAAAAAHABFPgAAAAAALgACnzYmDJlipo3b+7sMPAXderU0dy5c50dhtN89dVXslgsOnv27BXHXevrCY5Hfix/rvXfe/IjyhNyZPlyrf/eX8v5kQL/GmaxWLR69Wqbtscff9zmea8ovi5dumjMmDHODsNltGvXTidPnpS/v78kaenSpQoICMg3bseOHRoxYkQZRwdXRX50DPKjfZEf4SzkSPsjP9rXtZwfr5nH5KFoqlatqqpVqzo7DJdnjFFOTo4qVeJX8Go8PT0VEhJy1XE1a9Ysg2hwLSM/lg3yY9GRH1GekCMdj/xYdNdyfuQIvhN06dJFo0eP1vjx4xUYGKiQkBBNmTLF2n/27Fk9+OCDqlmzpvz8/HTbbbfpu+++s5nGtGnTFBQUJF9fXz344IN68sknbU6L2rFjh26//XbVqFFD/v7+6ty5s3bv3m3tr1OnjiTprrvuksVisb7/6+lV69atk7e3d75TWx577DHddttt1vdbtmxRx44d5ePjo/DwcI0ePVqZmZmlXk+OUNp1f//996tv37420xwzZoy6dOli7d+4caNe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aH+col/OREdHKyoqSn379tW6det09OhRbd26Vf/85z+1c+dOSdKoUaP0+uuva9myZTp48KCmTZumvXv32pzeUq9ePb311lvav3+/tm3bptjYWPn4+NjMq06dOlq/fr1SUlJ05syZQmOKjY3V7t279dxzz6l///4231BNmDBBW7du1ciRI7Vnzx4dPHhQH374Ybm9QcqVFGXd33bbbdq5c6fefPNNHTx4UE8//XS+hF2nTh1t27ZNR48e1f/+9z/l5uYWOs969epp1apV2rNnj7777jsNGjToiuPLs2PHjmncuHE6cOCA3nnnHc2fP1+PPfaY6tWrpz59+mj48OHasmWLvvvuO/39739XrVq11KdPH0l/3kn2888/15EjR7R79259+eWXatiwYYHzqVOnjjIyMrR+/Xr973//0/nz5wuNadCgQVq8eLGSkpKsp1dJkq+vrx5//HGNHTtWy5Yt0+HDh7V7927Nnz9fy5Yts++Kgd2QH52H/Fg65EeUBXKkc5AfS4f8aH8U+OWMxWLRp59+qk6dOumBBx7QjTfeqAEDBujnn39WcHCwpD+TZXx8vB5//HG1bNlSR44c0f333y9vb2/rdF5//XWdOXNGLVu21H333afRo0crKCjIZl6zZ89WUlKSwsPD1aJFi0JjuuGGG3TzzTdr7969Nhu59Of1SBs3btRPP/2kjh07qkWLFpo8ebLCwsLsuFbKRlHWfUxMjCZNmqTx48erTZs2OnfunM234NKfp025u7urUaNGqlmz5hWvh5ozZ46qVaumdu3aqXfv3oqJiVHLli0dupyOMnjwYP3xxx+6+eabFRcXp8cee0wjRoyQ9Oeddlu1aqU77rhDUVFRMsbo008/tX4jmpOTo7i4ODVs2FDdu3fXjTfeqJdffrnA+bRr104PP/yw7r33XtWsWVMzZ84sNKbY2Fj9+OOPqlWrltq3b2/T9+yzz2rSpElKSEiwzveTTz5RZGSkndYI7I386Dzkx9IhP6IskCOdg/xYOuRH+7OYyy8IQYV0++23KyQkRG+99ZazQ8E1qEuXLmrevLn1OaJAeUJ+hDORH1HekSPhLORHx+Aa/Aro/PnzWrx4sWJiYuTu7q533nlHX3zxhfVZnABwrSI/AkDhyJGA66PAr4DyTgV67rnndOHCBdWvX1/vv/++oqOjnR0aADgV+REACkeOBFwfp+gDAAAAAOACuMkeAAAAAAAugAIfAAAAAAAXQIEPAAAAAIALoMAHAAAAAMAFUOADAAAAAOACKPCBcqJLly4aM2aMs8MAgHKH/AgABSM/4nIU+ICk+++/XxaLRQ8//HC+vri4OFksFt1///1lHxgAOBn5EQAKRn5EeUSBD/yf8PBwrVixQn/88Ye17cKFC1q+fLlq167txMgAwLnIjwBQMPIjyhsKfOD/tGzZUuHh4Vq1apW1bdWqVapdu7ZatGhhbcvKytLo0aMVFBQkb29vdejQQTt27LCZ1saNG3XzzTfLy8tLoaGhevLJJ3Xp0iVrf2ZmpgYPHqyqVasqNDRUs2fPdvwCAkAJkR8BoGDkR5Q3FPjAXwwdOlRLliyxvn/jjTf0wAMP2IwZP3683n//fS1btky7d+/WDTfcoJiYGJ0+fVqS9Ouvv6pnz55q06aNvvvuOy1atEivv/66pk2bZp3GE088oY0bN+rDDz/UunXr9NVXX2n37t1ls5AAUALkRwAoGPkR5YoBYIYMGWL69OljTp06Zby8vMzRo0fN0aNHjbe3t/ntt99Mnz59zJAhQ0xGRobx8PAwiYmJ1s9evHjRhIWFmZkzZxpjjHnqqadM/fr1TW5urnXMwoULTdWqVU1OTo45d+6c8fT0NO+++661//fffzc+Pj7mscceK7NlBoCiID8CQMHIjyiPKjn7CwagPKlZs6Z69eqlpUuXyhijXr16qUaNGtb+w4cPKzs7W+3bt7e2eXh46Oabb9b+/fslSfv371dUVJQsFot1TPv27ZWRkaFffvlFZ86c0cWLF9W2bVtrf2BgoOrXr18GSwgAJUN+BICCkR9RnlDgA5cZOnSoRo4cKUlauHChk6MBgPKD/AgABSM/orzgGnzgMt27d9fFixeVnZ2tmJgYm766devK09NTX3/9tbUtOztbO3bsUKNGjSRJDRs2VHJysowx1jFff/21fH19dd1116lu3bry8PDQtm3brP1nzpzRTz/95OAlA4DSIT8CQMHIjygvOIIPXMbd3d16upS7u7tNX5UqVfTII4/oiSeeUGBgoGrXrq2ZM2fq/PnzGjZsmCTp0Ucf1dy5czVq1CiNHDlSBw4c0NNPP61x48bJzc1NVatW1bBhw/TEE0+oevXqCgoK0j//+U+5ufF9G4DyjfwIAAUjP6K8oMAHCuDn51do3/Tp05Wbm6v77rtP586dU+vWrfX555+rWrVqkqRatWrp008/1RNPPKFmzZopMDBQw4YN08SJE63TmDVrljIyMtS7d2/5+vrqH//4h9LS0hy+XABQWuRHACgY+RHlgcX89TwQAAAAAABQIXFOBwAAAAAALoACHwAAAAAAF0CBDwAAAACAC6DABwAAAADABVDgAwAAAADgAijwAQAAAABwART4AAAAAAC4AAp8AAAAAABcAAU+AAAAAAAugAIfAAAAAAAXQIEPAAAAAIAL+H/MB5cOPFaokwAAAABJRU5ErkJggg==",
            "text/plain": [
              "<Figure size 1200x1200 with 6 Axes>"
            ]
          },
          "metadata": {},
          "output_type": "display_data"
        }
      ],
      "source": [
        "print(\"Total number of tweets for each airline \\n \",data.groupby('airline')['airline_sentiment'].count().sort_values(ascending=False))\n",
        "airlines= ['US Airways','United','American','Southwest','Delta','Virgin America']\n",
        "plt.figure(1,figsize=(12, 12))\n",
        "for i in airlines:\n",
        "    indices= airlines.index(i)\n",
        "    plt.subplot(2,3,indices+1)\n",
        "    new_df=data[data['airline']==i]\n",
        "    count=new_df['airline_sentiment'].value_counts()\n",
        "    Index = [1,2,3]\n",
        "    plt.bar(Index,count, color=['red', 'green', 'blue'])\n",
        "    plt.xticks(Index,['negative','neutral','positive'])\n",
        "    plt.ylabel('Mood Count')\n",
        "    plt.xlabel('Mood')\n",
        "    plt.title('Count of Moods of '+i)"
      ]
    },
    {
      "cell_type": "markdown",
      "metadata": {
        "id": "6xGPy0L3K0v-"
      },
      "source": [
        "Looks like people are not having pleasant flights these days. It is important to know which airline pleases their costumers the most and vice versa, so we sill be looking at the percentage of the negative reviews for each airline."
      ]
    },
    {
      "cell_type": "code",
      "execution_count": 84,
      "metadata": {
        "colab": {
          "base_uri": "https://localhost:8080/",
          "height": 582
        },
        "id": "W8Qr1Fu1KTNE",
        "outputId": "3cbe0efd-34ac-4334-b898-493a588b228a"
      },
      "outputs": [
        {
          "name": "stderr",
          "output_type": "stream",
          "text": [
            "C:\\Users\\hp\\AppData\\Local\\Temp\\ipykernel_18936\\2654371610.py:4: FutureWarning: Series.__getitem__ treating keys as positions is deprecated. In a future version, integer keys will always be treated as labels (consistent with DataFrame behavior). To access a value by position, use `ser.iloc[pos]`\n",
            "  my_dict = {'American':neg_tweets[0] / total_tweets[0],'Delta':neg_tweets[3] / total_tweets[1],'Southwest': neg_tweets[6] / total_tweets[2],\n",
            "C:\\Users\\hp\\AppData\\Local\\Temp\\ipykernel_18936\\2654371610.py:5: FutureWarning: Series.__getitem__ treating keys as positions is deprecated. In a future version, integer keys will always be treated as labels (consistent with DataFrame behavior). To access a value by position, use `ser.iloc[pos]`\n",
            "  'US Airways': neg_tweets[9] / total_tweets[3],'United': neg_tweets[12] / total_tweets[4],'Virgin': neg_tweets[15] / total_tweets[5]}\n"
          ]
        },
        {
          "name": "stdout",
          "output_type": "stream",
          "text": [
            "            Percent Negative\n",
            "American            0.710402\n",
            "Delta               0.429793\n",
            "Southwest           0.490083\n",
            "US Airways          0.776862\n",
            "United              0.688906\n",
            "Virgin              0.359127\n"
          ]
        },
        {
          "data": {
            "image/png": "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nTunvXv32vVa9qBEAwAAAAAAZVanTp303nvvydPTUzVq1LDclTM3N1fu7u5av3693N3drbb5ewFWvnx5y2yoi88vJzc3V/fcc49eeeWVIsuqV69u+beHh4fVMpPJJLPZXPI3Vozx48erQYMGWrBgQZFMkrR48WIFBwdbLfPy8irx/l977TVNnTpVU6ZMUdOmTVWhQgU9/fTTdp9i6enpqQceeECffPKJevXqpU8++UQxMTFW/21atWqlefPmFdn24iy90kCJBgAAAAAAyqwKFSqoXr16RcZbtGihwsJCHTt2rMjpj5fTtGlTmc1mrVixwjJz6u9atmypr776SqGhoZZS6Ep4eHiosLDQrm1CQkI0ZMgQjRo1SjfeeKNl/O83RbjUDLqGDRvq22+/tRr757XYVq9ere7du6tv376S/rpZwa5duxQWFmZZx9PTs0S5+/Tpo65du2rbtm364Ycf9OKLL1qWtWzZUsnJyapWrZr8/Pxsv3EH4cYCAAAAAAAA/9CgQQP16dNHsbGxmj9/vtLT07Vu3TolJSVp8eLFl9wuNDRU/fr106OPPqoFCxYoPT1daWlp+vzzzyVJgwcP1qlTp9S7d2/98ssv2rt3r5YuXaq4uDi7SrHQ0FClpqYqKytLf/zxR4m3S0hI0JEjR/T9999bxipWrKgRI0Zo2LBhmjNnjvbu3asNGzborbfe0pw5cyRJjz/+uHbs2KGRI0darvs2e/ZsSbLMxKtfv75SUlK0Zs0abd++XY8//riOHj1aJPfPP/+s/fv368SJE5ecXdehQwcFBQWpT58+qlOnjtq2bWtZ1qdPH1WpUkXdu3fXypUrLV/jp556SocOHSrx18JezEQDAADAv5apa01nRyjzjJTS+2MFAJxt1qxZevHFFzV8+HAdPnxYVapU0S233KK77777stu99957GjVqlJ544gmdPHlStWrV0qhRoyRJNWrU0OrVqzVy5Ejdcccdys/PV+3atdWtWze5uZV8rtOkSZMUHx+v6dOnKzg4WPv37y/RdpUrV9bIkSMteS6aMGGCqlatqqSkJO3bt08BAQFq2bKlZb06deroyy+/1PDhwy132Rw9erQGDRpkOeVzzJgx2rdvn6KiouTj46OBAwcqOjpa2dnZltcZMWKE+vXrp7CwMP35559KT08vNqfJZFLv3r316quvaty4cVbLfHx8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vf/++5o9e7ZeeuklSX/9zrr//vvl6empn3/+WdOmTdPIkSOvyfsDypUrp9jYWM2ePdvq7+gvvvhChYWF6t27d7HbpaamaufOnUpJSdGiRYuUk5Oje+65R02bNtWGDRs0YcKEEn0f8/eukxgos9q3b29MmTLFMAzDOH/+vFGlShVj+fLlhmEYxvLlyw1Jxvfff29ZPykpyZBk7N271zL2+OOPG1FRUYZhGMa5c+cMHx8fY82aNVav079/f6N3795W+12wYIHVOomJiUbz5s0tz2vUqGGMHj26xO/liy++MG644QbL81mzZhmSjD179ljG3nnnHSMwMLDE+wQup1+/fkb37t2LXRYTE2M0btzYWLlypeHn52ecO3fOavmNN95ovP/++4ZhFP3ev9x+/+61114zWrVqdaXxUcZ9+eWXRqVKlQxvb2+jffv2RkJCgrF582bDMAxj2bJlhru7u5GRkWFZf9u2bYYkY926dYZhFP99OnToUKNjx46W5x07djSGDh1qtU5xv1sWL15sSDL+/PNPwzAMIz4+3rjrrrsMwzCMKVOmGDExMUbz5s2N7777zjAMw6hXr57xwQcfGIZhGB999JHRsGFDw2w2W/aXn59vlC9f3li6dKlx8uRJQ5KRlpZW7Nfhn8cfrn/FfV8axl+fG/z9/S3PV6xYYdSsWdPw8PAwWrdubTz99NPGqlWrbO5/1KhRRnR0tOV59+7djcTERKt1JBlff/21YRiGkZ6ebkiyfB676M033zRuuukmwzAMY8GCBUbbtm2N7t27G++9955hGIYRGRlpjBo16pI5/vm56Oeffzbc3d2NI0eOGIZhGEePHjXKlStnOTaefPJJo3PnzlbHEnApJTmO+vXrZ9SuXdu4cOGCZfmDDz5oxMTEWJ7Xrl3beOONNyzP/35sXNSlSxdj4sSJVmMfffSRUb16dcMwDGPp0qVGuXLljMOHD1uWf/fdd8XuCygN27dvNyRZ/o42DMO4/fbbjb59+xqGUfxn/cDAQCM/P98y9t577xk33HCD5bOQYRjG9OnTDUnGxo0bDcP432eoP/74wzAM/t51JmailVE7d+7UunXrLO14uXLlFBMTU+S0g7/PEgsMDLScSvb3sWPHjkmS9uzZo7y8PHXt2tUy08HX11dz587V3r17rfbbunXrS2Y7duyYjhw5oi5dulxyne+//15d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8KI+ffqoSpUq6t69u1auXKn09HSlpaXpqaee0qFDh5Senq6EhAStXbtWBw4c0LJly7R79241btzYkjE9PV2bNm3SiRMnir3RAq4vgwYN0q5du/TUU09ZftZOnjxZn376qYYPH25ZLyIiQu+//77Wr1+v/fv369tvv9WoUaPUqVOnYgvb48eP67///a/69etX5LNVbGysFixYUOwNZS4nIiJCn376qcLDw+Xr6ys3Nzd16NDB6tiQSv65qFKlSrr//vv1zDPP6I477lDNmjUtyy5+DXbs2KFdu3bpiy++UFBQkAICAuzKjLKhpMeRvS7+T/SsrCz98ccfkqRx48Zp7ty5Gj9+vLZt26bt27frs88+05gxYyRJkZGRatCggfr166fNmzdr5cqVRYpsoLT5+voqJiZGCQkJyszM1COPPGLX9g899JDMZrMGDhyo7du3a+nSpXr99dclya4yDtcGJVoZNGPGDEVGRhY5bUH66zo5v/76q7Zs2XJF+54wYYLGjh2rpKQkNW7cWN26ddPixYtVp04du/bTr18/TZkyRe+++65uuukm3X333dq9e7ckqXnz5po8ebJeeeUVNWnSRPPmzeM27HCKJUuWqHr16goNDVW3bt20fPlyvfnmm/rmm2/k7u4uk8mkb7/9Vh06dFBcXJwaNGhgObUnMDCw2H0OGDBADRs2VOvWrVW1alWtXr1a9957r4YNG6YhQ4YoPDxca9as0dixY6/xu8X1wtfXV23bttUbb7yhDh06qEmTJho7dqwGDBigt99+WyaTSd98840qVaqkDh06KDIyUnXr1lVycrJlH1FRURo7dqyeffZZ3XzzzTpz5oxiY2OtXmfEiBFyd3dXWFiYqlatatc1/Dp27KjCwkKraz5FREQUGfPx8dGPP/6oWrVq6f7771fjxo3Vv39/nTt3Tn5+fvLx8dGOHTvUo0cPNWjQQAMHDtTgwYP1+OOPS/rrd163bt3UqVMnVa1aVZ9++umVfVHxr1G3bl39+OOP2rFjhyIjI9W2bVt9/vnn+uKLL9StWzfLelFRUZozZ47uuOMONW7cWE8++aSioqIuOfN97ty5qlChQrHXc+3SpYvKly+vjz/+2K6sJT0O7Plc1L9/fxUUFFjuiHtRxYoV9eqrr6p169a6+eabLcXhxZltwN+V9Diy16RJk5SSkqKQkBC1aNFC0l/H4qJFi7Rs2TLdfPPNuuWWW/TGG2+odu3akv66vMDXX3+tP//8U23atNFjjz1muXMncC31799ff/zxh6Kioqyu0VcSfn5++u9//6tNmzYpPDxco0eP1rhx4ySJ05ZdkMngpFkAAADguvfRRx9p2LBhOnLkSLGnpAIAXMO8efMUFxen7Oxsm9cMx7XFNdEAAACA61heXp4yMzP18ssv6/HHH6dAAwAXM3fuXNWtW1fBwcHavHmzRo4cqZ49e1KguSDmaAMAAADXsVdffVWNGjVSUFCQEhISnB0HAPAPWVlZ6tu3rxo3bqxhw4bpwQcf1AcffODsWCgGp3MCAAAAAAAANjATDQAAAAAAALCBEg0AAAAAAACwgRINAAAAAAAAsIESDQAAAAAAALCBEg0AAOBfKi0tTSaTSadPn77seo888oiio6MtzyMiIvT000+XajYAAIDrDSUaAACAi1u7dq3c3d111113WY23b99emZmZ8vf3t2t/8+fP14QJExwZEQAA4LpHiQYAAODiZsyYoSeffFI//vijjhw5Yhn39PRUUFCQTCZTsdsVFhbKbDYXGa9cubIqVqxYankBAACuR5RoAAAALiw3N1fJyckaNGiQ7rrrLs2ePduy7J+nc86ePVsBAQFauHChwsLC5OXlpYyMjCL7/OfpnKGhoZo4caIeffRRVaxYUbVq1dIHH3xgtc3BgwfVs2dPBQQEqHLlyurevbv2799vlaVNmzaqUKGCAgICdOutt+rAgQOO/FIAAAA4FSUaAACAC/v888/VqFEjNWzYUH379tXMmTNlGMYl18/Ly9Mrr7yiDz/8UNu2bVO1atVK9DqTJk1S69attXHjRj3xxBMaNGiQdu7cKUk6f/68oqKiVLFiRa1cuVKrV6+Wr6+vunXrpoKCAl24cEHR0dHq2LGjtmzZorVr12rgwIGXnCEHAADwb1TO2QEAAABwaTNmzFDfvn0lSd26dVN2drZWrFihiIiIYtc/f/683n33XTVv3tyu17nzzjv1xBNPSJJGjhypN954Q8uXL1fDhg2VnJwss9msDz/80FKMzZo1SwEBAUpLS1Pr1q2VnZ2tu+++WzfeeKMkqXHjxlf4jgEAAFwTM9EAAABc1M6dO7Vu3Tr17t1bklSuXDnFxMRoxowZl9zG09NTzZo1s/u1/r6NyWRSUFCQjh07JknavHmz9uzZo4oVK8rX11e+vr6qXLmyzp07p71796py5cp65JFHFBUVpXvuuUdTp05VZmam3RkAAABcGTPRAAAAXNSMGTN04cIF1ahRwzJmGIa8vLz09ttvF7tN+fLlr+g0Sg8PD6vnJpPJclOC3NxctWrVSvPmzSuyXdWqVSX9NTPtqaee0pIlS5ScnKwxY8YoJSVFt9xyi91ZAAAAXBElGgAAgAu6cOGC5s6dq0mTJumOO+6wWhYdHa1PP/1UjRo1uiZZWrZsqeTkZFWrVk1+fn6XXK9FixZq0aKFEhIS1K5dO33yySeUaAAA4LrB6ZwAAAAuaNGiRfrjjz/Uv39/NWnSxOrRo0ePy57S6Wh9+vRRlSpV1L17d61cuVLp6elKS0vTU089pUOHDik9PV0JCQlau3atDhw4oGXLlmn37t1cFw0AAFxXKNEAAABc0IwZMxQZGSl/f/8iy3r06KFff/1VW7ZsuSZZfHx89OOPP6pWrVq6//771bhxY/Xv31/nzp2Tn5+ffHx8tGPHDvXo0UMNGjTQwIEDNXjwYD3++OPXJB8AAMC1YDIud490AAAAAAAAAMxEAwAAAAAAAGyhRAMAAAAAAABsoEQDAAAAAAAAbKBEAwAAAAAAAGygRAMAAAAAAABsoEQDAAAAAAAAbKBEAwAAAAAAAGygRAMAAAAAAABsoEQDAAAAAAAAbKBEAwAAAAAAAGygRAMAAAAAAABsoEQDAAAAAAAAbPh/1XZbdOPyUjUAAAAASUVORK5CYII=",
            "text/plain": [
              "<Figure size 1500x600 with 1 Axes>"
            ]
          },
          "metadata": {},
          "output_type": "display_data"
        }
      ],
      "source": [
        "neg_tweets = data.groupby(['airline','airline_sentiment']).count().iloc[:,0]\n",
        "total_tweets = data.groupby(['airline'])['airline_sentiment'].count()\n",
        "\n",
        "my_dict = {'American':neg_tweets[0] / total_tweets[0],'Delta':neg_tweets[3] / total_tweets[1],'Southwest': neg_tweets[6] / total_tweets[2],\n",
        "'US Airways': neg_tweets[9] / total_tweets[3],'United': neg_tweets[12] / total_tweets[4],'Virgin': neg_tweets[15] / total_tweets[5]}\n",
        "perc = pd.DataFrame.from_dict(my_dict, orient = 'index')\n",
        "perc.columns = ['Percent Negative']\n",
        "print(perc)\n",
        "ax = perc.plot(kind = 'bar', rot=0, colormap = 'Greens_r', figsize = (15,6))\n",
        "ax.set_xlabel('Airlines')\n",
        "ax.set_ylabel('Percentage of negative tweets')\n",
        "plt.show()"
      ]
    },
    {
      "cell_type": "markdown",
      "metadata": {
        "id": "6fe6Jz1CNA0n"
      },
      "source": [
        "* United, US Airways, American substantially get negative reactions.\n",
        "* Tweets for Virgin America are the most balanced."
      ]
    },
    {
      "cell_type": "code",
      "execution_count": 85,
      "metadata": {
        "colab": {
          "base_uri": "https://localhost:8080/",
          "height": 801
        },
        "id": "qH5WQkh_K6UO",
        "outputId": "c0bb81c3-fec0-4bb5-9ec3-868d8b64c117"
      },
      "outputs": [
        {
          "data": {
            "image/png": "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+J73/O/LE/v27ZuTTjopp512Wtq2bZuOHTtm5MiRDV4zd+7cHHvssVl//fVTVVWV3XffPU899dRHOoannnoqu+22W1q3bp2qqqpst912efzxx0v7J06cmC984Qtp3rx5unTpkpNOOilvvvlmaX+3bt1y4YUX5uijj07r1q2z0UYb5ac//Wlpf/fu3ZMk2267bSoqKtK3b9/3Pc4TTzwxJ598ctZdd9106NAhP/vZz/Lmm2/mqKOOSuvWrdOjR4/ceeedDeb/85//nL333jutWrVKhw4dcvjhh+ef//znR/7z69atW5LkoIMOSkVFRen5qiKWAQAAAGusN998MyNGjMjjjz+e8ePHp1GjRjnooIOydOnS933NGWeckYsuuijPPfdcevfu/ZE+57rrrkvLli3z6KOP5pJLLsn555+fcePGlfZ/+ctfzpw5c3LnnXdmypQp6dOnT/bYY4+8/vrrH/regwYNyoYbbpjJkydnypQpOeOMM9K0adMkyUsvvZS99torBx98cJ5++unceOONmThxYoYNG9bgPS699NJsv/32efLJJ/P1r389J5xwQp5//vkkyWOPPZYkuffeezNr1qzcfPPNH3ic6623Xh577LGceOKJOeGEE/LlL385O++8c5544on0798/hx9+eP79738n+U8k3H333bPtttvm8ccfz1133ZXZs2fnK1/5ykf+85s8eXKS5Je//GVmzZpVer6quAwTAAAAWGMdfPDBDZ7/4he/yPrrr59nn302rVq1WuZrzj///Oy5557L9Tm9e/fOueeemyTZZJNNctVVV2X8+PHZc889M3HixDz22GOZM2dOKisrkyTf//73c+utt+Z3v/tdhgwZ8oHvPXPmzJx66qnZfPPNS+//jlGjRmXQoEE5+eSTS/uuvPLK7Lrrrrn66quzzjrrJEn22WeffP3rX0+SnH766bnsssty//33Z7PNNsv666+fJGnXrt0HXpaaJFtvvXXOPvvsJMmZZ56Ziy66KOutt16OO+64JMk555yTq6++Ok8//XR22mmnXHXVVdl2221z4YUXlt7jF7/4Rbp06ZK//vWv2XTTTT/0z++d+dq0afOh860MziwDAAAA1lgvvPBCvvrVr2bjjTdOVVVV6RK+mTNnvu9rtt9+++X+nP8+A61Tp06ZM2dOkv9cRjl//vy0a9curVq1Kj2mT59euiT0g4wYMSLHHnts+vXrl4suuqjBa5566qmMHj26wfsOGDAgS5cuzfTp05c5X0VFRTp27Fiab0WPs3HjxmnXrl169epV2tahQ4ckaXDs999/f4P53ol+7z6OD/rzW92cWQYAAACssfbbb7907do1P/vZz9K5c+csXbo0W221VRYtWvS+r2nZsuVyf847l0W+o6KionSp5/z589OpU6dMmDDhPa9r06bNh773yJEjc9hhh2Xs2LG58847c+655+Y3v/lNDjrooMyfPz//8z//k5NOOuk9r9too40+0nzLY1nv8+5tFRUVSdLg2Pfbb79cfPHF73mvTp06rfT5VgaxDAAAAFgjvfbaa3n++efzs5/9LF/4wheSZJk37F/V+vTpk9ra2jRp0mSFb06/6aabZtNNN83w4cPz1a9+Nb/85S9z0EEHpU+fPnn22WfTo0ePFZ6vWbNmSbLMX/78uPr06ZPf//736datW5o0WfEM1bRp01Uy37K4DBMAAABYI6277rpp165dfvrTn+bFF1/MfffdlxEjRqz2Ofr165eampoceOCBueeeezJjxow8/PDDOeussxr8quWyvPXWWxk2bFgmTJiQv//973nooYcyefLkbLHFFkn+c/+xhx9+OMOGDcvUqVPzwgsv5A9/+MN7bvD/Qdq3b5/mzZuXbr4/b968j3W87zZ06NC8/vrr+epXv5rJkyfnpZdeyt13352jjjpqueJXt27dMn78+NTW1uZf//rXSptvWcQyAAAAYI3UqFGj/OY3v8mUKVOy1VZbZfjw4fne97632ueoqKjIHXfckV122SVHHXVUNt100xx66KH5+9//XrrH1/tp3LhxXnvttRxxxBHZdNNN85WvfCV77713zjvvvCT/udfXAw88kL/+9a/5whe+kG233TbnnHNOOnfu/JHna9KkSa688sr85Cc/SefOnXPAAQd8rON9t86dO+ehhx7KkiVL0r9///Tq1Ssnn3xy2rRpk0aNPnqWuvTSSzNu3Lh06dIl22677Uqbb1kq6uvr61fpJ5RJXV1dqqurM2/evFRVVZV7HAAAAGAVWLBgQaZPn57u3buXfvmRtdMH/buwPJ3ImWUAAAAAUBDLAAAAAMpoyy23TKtWrZb5GDNmTLnHW+v4NUwAAACAMrrjjjuyePHiZe77sHuasfKJZQAAAABl1LVr13KPwLu4DBMAAAAACmIZAAAAABTEMgAAAAAoiGUAAAAAUBDLAAAAAKAglgEAAACwQkaOHJltttmm3GOsVE3KPQAAAABAOXU7Y+xq/bwZFw1crZ+3slRUVOSWW27JgQceWNp2yimn5MQTTyzfUKuAWAYAAADACmnVqlVatWpV7jFWKrEMAADgE67Xdb3KPcJab9rgaeUegbVY375907t376yzzjq59tpr06xZsxx//PEZOXJkkmTu3Lk55ZRT8oc//CELFy7M9ttvn8suuyxbb7116T2+853v5Morr8xbb72VQw45JOutt17uuuuuTJ06NUkyefLkfOtb38qTTz6ZxYsXZ5tttslll12WPn36JEm6deuWJDnooIOSJF27ds2MGTMycuTI3HrrrZk6dWruueee7L///qmtrU2bNm1Kn/2Nb3wj06ZNy3333ZckmThxYs4888w8/vjjWW+99XLQQQdl1KhRadmy5ar9g/yI3LMMAAAA4BPuuuuuS8uWLfPoo4/mkksuyfnnn59x48YlSb785S9nzpw5ufPOOzNlypT06dMne+yxR15//fUkyZgxY/Ld7343F198caZMmZKNNtooV199dYP3f+ONNzJ48OBMnDgxjzzySDbZZJPss88+eeONN5L8J6YlyS9/+cvMmjWr9Pzd9thjj7Rp0ya///3vS9uWLFmSG2+8MYMGDUqSvPTSS9lrr71y8MEH5+mnn86NN96YiRMnZtiwYSv/D20FObMMAAAA4BOud+/eOffcc5Mkm2yySa666qqMHz8+zZs3z2OPPZY5c+aksrIySfL9738/t956a373u99lyJAh+eEPf5hjjjkmRx11VJLknHPOyT333JP58+eX3n/33Xdv8Hk//elP06ZNmzzwwAPZd999s/766ydJ2rRpk44dOy5zxsaNG+fQQw/NDTfckGOOOSZJMn78+MydOzcHH3xwkmTUqFEZNGhQTj755NKxXHnlldl1111z9dVXZ5111llJf2IrzpllAAAAAJ9wvXv3bvC8U6dOmTNnTp566qnMnz8/7dq1K90/rFWrVpk+fXpeeumlJMnzzz+fHXbYocHr//v57Nmzc9xxx2WTTTZJdXV1qqqqMn/+/MycOXO55hw0aFAmTJiQV155Jcl/zmobOHBg6bLMp556KqNHj24w64ABA7J06dJMnz59uT5rVXFmGQAAAMAnXNOmTRs8r6ioyNKlSzN//vx06tQpEyZMeM9r3n3fsA8zePDgvPbaa7niiivStWvXVFZWpqamJosWLVquOT/72c/mM5/5TH7zm9/khBNOyC233JLRo0eX9s+fPz//8z//k5NOOuk9r91oo42W67NWFbEMAAAA4FOqT58+qa2tTZMmTUo34f9vm222WSZPnpwjjjiitO2/7zn20EMP5cc//nH22WefJMnLL7+cf/7znw3WNG3aNEuWLPnQmQYNGpQxY8Zkww03TKNGjTJw4MAG8z777LPp0aPHRz3E1c5lmAAAAACfUv369UtNTU0OPPDA3HPPPZkxY0YefvjhnHXWWXn88ceTJCeeeGJ+/vOf57rrrssLL7yQ73znO3n66adTUVFRep9NNtkkv/rVr/Lcc8/l0UcfzaBBg9K8efMGn9WtW7eMHz8+tbW1+de//vW+Mw0aNChPPPFEvvvd7+ZLX/pS6V5qSXL66afn4YcfzrBhwzJ16tS88MIL+cMf/uAG/wAAAACfFDMuGvjhiz6hKioqcscdd+Sss87KUUcdlVdffTUdO3bMLrvskg4dOiT5T7z629/+llNOOSULFizIV77ylRx55JF57LHHSu/z85//PEOGDEmfPn3SpUuXXHjhhTnllFMafNall16aESNG5Gc/+1k22GCDzJgxY5kz9ejRIzvssEMee+yxXH755Q329e7dOw888EDOOuusfOELX0h9fX0+85nP5JBDDlmpfy4fR0V9fX19uYdYFerq6lJdXZ158+alqqqq3OMAAACssF7X9Sr3CGu9aYOnlXsE3seCBQsyffr0dO/e/RPxS4qfFnvuuWc6duyYX/3qV+UeZaX5oH8XlqcTObMMAAAAYA3273//O9dcc00GDBiQxo0b59e//nXuvffejBs3rtyjfSKJZQAAAABrsHcu1fzud7+bBQsWZLPNNsvvf//79OvXr9yjfSKJZQAAAABrsObNm+fee+8t9xifGn4NEwAAAAAKYhkAAAAAFMQyAAAAACiIZQAAAABQEMsAAAAAoCCWAQAAAEBBLAMAAABgperWrVsuv/zyco+xQpqUewAAAACAshpZvZo/b97q/byPoG/fvtlmm20+tYFrZXJmGQAAAAAfqr6+Pm+//Xa5x1jlxDIAAACAT7C+ffvmpJNOymmnnZa2bdumY8eOGTlyZGn/3Llzc+yxx2b99ddPVVVVdt999zz11FOl/UceeWQOPPDABu958sknp2/fvqX9DzzwQK644opUVFSkoqIiM2bMyIQJE1JRUZE777wz2223XSorKzNx4sS89NJLOeCAA9KhQ4e0atUqn/3sZ3Pvvfeuhj+J1UMsAwAAAPiEu+6669KyZcs8+uijueSSS3L++edn3LhxSZIvf/nLmTNnTu68885MmTIlffr0yR577JHXX3/9I733FVdckZqamhx33HGZNWtWZs2alS5dupT2n3HGGbnooovy3HPPpXfv3pk/f3722WefjB8/Pk8++WT22muv7Lfffpk5c+YqOfbVzT3LAAAAAD7hevfunXPPPTdJsskmm+Sqq67K+PHj07x58zz22GOZM2dOKisrkyTf//73c+utt+Z3v/tdhgwZ8qHvXV1dnWbNmqVFixbp2LHje/aff/752XPPPUvP27Ztm6233rr0/IILLsgtt9yS2267LcOGDfu4h1p2YhkAAADAJ1zv3r0bPO/UqVPmzJmTp556KvPnz0+7du0a7H/rrbfy0ksvrZTP3n777Rs8nz9/fkaOHJmxY8dm1qxZefvtt/PWW285swwAAACA1aNp06YNnldUVGTp0qWZP39+OnXqlAkTJrznNW3atEmSNGrUKPX19Q32LV68+CN/dsuWLRs8P+WUUzJu3Lh8//vfT48ePdK8efN86UtfyqJFiz7ye36SiWUAAAAAn1J9+vRJbW1tmjRpkm7dui1zzfrrr58///nPDbZNnTq1QYBr1qxZlixZ8pE+86GHHsqRRx6Zgw46KMl/zjSbMWPGCs3/SeQG/wAAAACfUv369UtNTU0OPPDA3HPPPZkxY0YefvjhnHXWWXn88ceTJLvvvnsef/zxXH/99XnhhRdy7rnnvieedevWLY8++mhmzJiRf/7zn1m6dOn7fuYmm2ySm2++OVOnTs1TTz2Vww477APXf9o4swwAAABYu42cV+4JVlhFRUXuuOOOnHXWWTnqqKPy6quvpmPHjtlll13SoUOHJMmAAQPy7W9/O6eddloWLFiQo48+OkcccUSmTZtWep9TTjklgwcPTs+ePfPWW29l+vTp7/uZP/jBD3L00Udn5513znrrrZfTTz89dXV1q/xYV5eK+v++aHUNUVdXl+rq6sybNy9VVVXlHgcAAGCF9bquV7lHWOtNGzztwxdRFgsWLMj06dPTvXv3rLPOOuUehzL6oH8XlqcTuQwTAAAAAApiGQAAAAAUxDIAAAAAKIhlAAAAAFAQywAAAACgIJYBAAAAQEEsAwAAAICCWAYAAAAABbEMAAAAYC01YcKEVFRUZO7cuR+4rlu3brn88stXy0zlJpYBAAAArKV23nnnzJo1K9XV1UmS0aNHp02bNu9ZN3ny5AwZMmQ1T1ceTco9AAAAAEA59bqu12r9vGmDp63Wz/sgzZo1S8eOHT903frrr78apvlkcGYZAAAAwCdY3759M2zYsAwbNizV1dVZb7318u1vfzv19fVJkn/961854ogjsu6666ZFixbZe++988ILL5Re//e//z377bdf1l133bRs2TJbbrll7rjjjiQNL8OcMGFCjjrqqMybNy8VFRWpqKjIyJEjkzS8DPOwww7LIYcc0mDGxYsXZ7311sv111+fJFm6dGlGjRqV7t27p3nz5tl6663zu9/9bhX/Sa0cYhkAAADAJ9x1112XJk2a5LHHHssVV1yRH/zgB7n22muTJEceeWQef/zx3HbbbZk0aVLq6+uzzz77ZPHixUmSoUOHZuHChXnwwQczbdq0XHzxxWnVqtV7PmPnnXfO5ZdfnqqqqsyaNSuzZs3KKaec8p51gwYNyh//+MfMnz+/tO3uu+/Ov//97xx00EFJklGjRuX666/PNddck2eeeSbDhw/P1772tTzwwAOr4o9npXIZJgAAAMAnXJcuXXLZZZeloqIim222WaZNm5bLLrssffv2zW233ZaHHnooO++8c5JkzJgx6dKlS2699dZ8+ctfzsyZM3PwwQenV6//XG668cYbL/MzmjVrlurq6lRUVHzgpZkDBgxIy5Ytc8stt+Twww9Pktxwww3Zf//907p16yxcuDAXXnhh7r333tTU1JQ+c+LEifnJT36SXXfddWX+0ax0ziwDAAAA+ITbaaedUlFRUXpeU1OTF154Ic8++2yaNGmSHXfcsbSvXbt22WyzzfLcc88lSU466aR85zvfyec+97mce+65efrppz/WLE2aNMlXvvKVjBkzJkny5ptv5g9/+EMGDRqUJHnxxRfz73//O3vuuWdatWpVelx//fV56aWXPtZnrw7OLAMAAABYgx177LEZMGBAxo4dm3vuuSejRo3KpZdemhNPPHGF33PQoEHZddddM2fOnIwbNy7NmzfPXnvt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TmnN9OnTM3DgwOy2226ZOnVqTj755Bx77LG5++67V9IhAwAAAMCyVdTX19d/nDdo27Ztvve97+VLX/pS1l9//dxwww350pe+lCT5y1/+ki222CKTJk3KTjvtlDvvvDP77rtvXnnllXTo0CFJcs011+T000/Pq6++mmbNmuX000/P2LFj8+c//7n0GYceemjmzp2bu+666yPPVVdXl+rq6sybNy9VVVUf5xABAADKa2R1uSdg5LxyTwB8DMvTiVb4nmVLlizJb37zm7z55pupqanJlClTsnjx4vTr16+0ZvPNN89GG22USZMmJUkmTZqUXr16lUJZkgwYMCB1dXWls9MmTZrU4D3eWfPOe7yfhQsXpq6ursEDAAAAAJbHcseyadOmpVWrVqmsrMzxxx+fW265JT179kxtbW2aNWuWNm3aNFjfoUOH1NbWJklqa2sbhLJ39r+z74PW1NXV5a233nrfuUaNGpXq6urSo0uXLst7aAAAAACs5ZY7lm222WaZOnVqHn300ZxwwgkZPHhwnn322VUx23I588wzM2/evNLj5ZdfLvdIAAAAAHzKNFneFzRr1iw9evRIkmy33XaZPHlyrrjiihxyyCFZtGhR5s6d2+DsstmzZ6djx45Jko4dO+axxx5r8H7v/Frmu9f89y9ozp49O1VVVWnevPn7zlVZWZnKysrlPRwAAAAAKFnhe5a9Y+nSpVm4cGG22267NG3aNOPHjy/te/755zNz5szU1NQkSWpqajJt2rTMmTOntGbcuHGpqqpKz549S2ve/R7vrHnnPQAAAABgVVmuM8vOPPPM7L333tloo43yxhtv5IYbbsiECRNy9913p7q6Osccc0xGjBiRtm3bpqqqKieeeGJqamqy0047JUn69++fnj175vDDD88ll1yS2tranH322Rk6dGjprLDjjz8+V111VU477bQcffTRue+++3LTTTdl7NixK//oAQAAAOBdliuWzZkzJ0cccURmzZqV6urq9O7dO3fffXf23HPPJMlll12WRo0a5eCDD87ChQszYMCA/PjHPy69vnHjxrn99ttzwgknpKamJi1btszgwYNz/vnnl9Z07949Y8eOzfDhw3PFFVdkww03zLXXXpsBAwaspEMGAAAAgGWrqK+vry/3EKtCXV1dqqurM2/evFRVVZV7HAAAgBU3srrcEzByXrknAD6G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5IILLsjpp5+ekSNHplmzZrnmmmvSvXv3XHrppUmSLbbYIhMnTsxll12WAQMGrKRDBwAAAICGPtY9y+bNm5ckadu2bZJkypQpWbx4cfr161das/nmm2ejjTbKpEmTkiSTJk1Kr1690qFDh9KaAQMGpK6uLs8880xpzbvf450177zHsixcuDB1dXUNHgAAAACwPFY4li1dujQnn3xyPve5z2WrrbZKktTW1qZZs2Zp06ZNg7UdOnRIbW1tac27Q9k7+9/Z90Fr6urq8tZbby1znlGjRqW6urr06NKly4oeGgAAAABrqRWOZUOHDs2f//zn/OY3v1mZ86ywM888M/PmzSs9Xn755XKPBAAAAMCnzHLds+wdw4YNy+23354HH3wwG264YWl7x44ds2jRosydO7fB2WWzZ89Ox44dS2see+yxBu/3zq9lvnvNf/+C5uzZs1NVVZXmzZsvc6bKyspUVlauyOEAAAAAQJLlPLOsvr4+w4YNyy233JL77rsv3bt3b7B/u+22S9OmTTN+/PjStueffz4zZ85MTU1NkqSmpibTpk3LnDlzSmvGjRuXqqqq9OzZs7Tm3e/xzpp33gMAAAAAVoXlOrNs6NChueGGG/KHP/whrVu3Lt1jrLq6Os2bN091dXWOOeaYjBgxIm3btk1VVVVOPPHE1NTUZKeddkqS9O/fPz179szhhx+eSy65JLW1tTn77LMzdOjQ0plhxx9/fK666qqcdtppOfroo3PfffflpptuytixY1fy4QMAAADA/1muM8uuvvrqzJs3L3379k2nTp1KjxtvvLG05rLLLsu+++6bgw8+OLvssks6duyYm2++ubS/cePGuf3229O4cePU1NTka1/7Wo444oicf/75pTXdu3fP2LFjM27cuGy99da59NJLc+2112bAgAEr4ZABAAAAYNmW68yy+vr6D12zzjrr5Ec/+lF+9KMfve+arl275o477vjA9+nbt2+efPLJ5RkPAAAAAD6WFf41TAAAAABY06zQr2GyenRbcEO5R1jrzSj3AAAAAMBq5cwyAAAAACiIZQAAAABQEMsAAAAAoCCWAQAAAEBBLAMAAACAglgGAAAAAAWxDAAAAAAKYhkAAAAAFMQyAAAAACiIZQAAAABQEMsAAAAAoCCWAQAAAEBBLAMAAACAglgGAAAAAAWxDAAAAAAKYhkAAAAAFMQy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AAAAAFAQywAAAACgIJYBAAAAQEEsAwAAAICCWAYAAAAABbEMAAAAAApiGQAAAAAUxDIAAAAAKIhlAAAAAFAQywAAAACgsNJj2ciRI1NRUdHgsfnmm5f2L1iwIEOHDk27du3SqlWrHHzwwZk9e3aD95g5c2YGDhyYFi1apH379jn11FPz9ttvr+xRAQAAAKCBJqviTbfccsvce++9//chTf7vY4YPH56xY8fmt7/9baqrqzNs2LB88YtfzEMPPZQkWbJkSQYOHJiOHTvm4YcfzqxZs3LEEUekadOmufDCC1fFuAAAAACQZBXFsiZNmqRjx47v2T5v3rz8/Oc/zw033JDdd989SfLLX/4yW2yxRR555JHstNNOueeee/Lss8/m3nvvTYcOHbLNNtvkggsuyOmnn56RI0emWbNmq2JkAAAAAFg1seyFF15I586ds84666SmpiajRo3KRhttlClTpmTx4sXp169fae3mm2+ejTbaKJMmTcpOO+2USZMmpVevXunQoUNpzYABA3LCCSfkmWeeybbbbrvMz1y4cGEWLlxYel5XV7cqDg0AAAAog17X9Sr3CGu9aYOnlXuE1WKl37Nsxx13zOjRo3PXXXfl6quvzvTp0/OFL3whb7zxRmpra9OsWbO0adOmwWs6dOiQ2traJEltbW2DUPbO/nf2vZ9Ro0alurq69OjSpcvKPTAAAAAA1ngr/cyyvffeu/TPvXv3zo477piuXbvmpptuSvPmzVf2x5WceeaZGTFiROl5XV2dYAYAAADAclnpZ5b9tzZt2mTTTTfNiy++mI4dO2bRokWZO3dugzWzZ88u3eOsY8eO7/l1zHeeL+s+aO+orKxMVVVVgwcAAAAALI9VHsvmz5+fl156KZ06dcp2222Xpk2bZvz48aX9zz//fGbOnJmampokSU1NTaZNm5Y5c+aU1owbNy5VVVXp2bPnqh4XAAAAgLXYSr8M85RTTsl+++2Xrl275pVXXsm5556bxo0b56tf/Wqqq6tzzDHHZMSIEWnbtm2qqqpy4oknpqamJjvttFOSpH///unZs2cOP/zwXHLJJamtrc3ZZ5+doUOHprKycmWPCwAAAAAlKz2W/eMf/8hXv/rVvPbaa1l//fXz+c9/Po888kjWX3/9JMlll12WRo0a5eCDD87ChQszYMCA/PjHPy69vnHjxrn99ttzwgkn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mTnllFNy3nnnpXXr1vn973+f9u3bZ9CgQf730KeAWMZKM3HixPzpT3/KNttsU+5RoKzOO++8XHvttfnmN7+Zs88+O2eddVZmzJiRW2+9Neecc065x4NV5p2/IE2dOjUDBgxIq1atSvuaNWuWbt265eCDDy7TdLD6fPGLX8xhhx2WTTbZJK+99lr23nvvJMmTTz6ZHj16lHk6WLWWLl1a+ud77703p59+ei688MLU1NQkSSZNmpSzzz47F154YblGhNXiueeey69//eskSZMmTfLWW2+lVatWOf/883PAAQfkhBNOKPOEfBCxjJWmS5cu77n0EtZGY8aMyc9+9rMMHDgwI0eOzFe/+tV85jOfSe/evfPII4/kpJNOKveIsEqce+65SZJu3brl0EMPTWVlZZkngvK47LLL0q1bt7z88su55JJLSuF41qxZ+frXv17m6WD1Ofnkk3PNNdfk85//fGnbgAED0qJFiwwZMiTPPfdcGaeDVatly5alK0w6deqUl156KVtuuWWS5J///Gc5R+MjEMtYaS6//PKcccYZ+clPfpJu3bqVexwom9ra2vTq1StJ0qpVq8ybNy9Jsu++++bb3/52OUeD1WL33XfPq6++mg033DBJ8thjj+WGG25Iz549M2TIkDJPB6veokWLcsopp7xn+/Dhw8swDZTPSy+9lDZt2rxne3V1dWbMmLHa54HVaaeddsrEiROzxRZbZJ999sk3v/nNTJs2LTfffHN22mmnco/Hh2hU7gFYcxxyyCGZMGFCPvOZz6R169Zp27ZtgwesLTbccMPMmjUrSfKZz3ym9KtnkydPdqYNa4XDDjss999/f5L/xON+/frlsccey1lnnZXzzz+/zNPBqtehQ4ccffTRmThxYrlHgbL67Gc/mxEjRmT27NmlbbNnz86pp56aHXbYoYyTwar3gx/8oPSjLuedd1722GOP3HjjjenWrVt+/vOfl3k6PkxFvevmWEmuu+66D9w/ePDg1TQJlNcZZ5yRqqqqfOtb38qNN96Yr33ta+nWrVtmzpyZ4cOH56KLLir3iLBKrbvuunnkkUey2Wab5corr8yNN96Yhx56KPfcc0+OP/74/O1vfyv3iLBK3XrrrRk9enTuuOOOdOvWLUcffXSOOOKIdO7cudyjwWr14osv5qCDDspf//rX0i/Evvzyy9lkk01y6623uocf8IkllgGsYo888kgefvjhbLLJJtlvv/3KPQ6scq1atcqf//zndOvWLfvvv38+97nP5fTTT8/MmTOz2Wab5a233ir3iLBavPrqq/nVr36V0aNH57nnnsuAAQNy9NFHZ//992/wa7GwJquvr8+4cePyl7/8JUmyxRZbpF+/fg1+FRPWRJMnT87SpUtLZ5e949FHH03jxo2z/fbbl2kyPgqxjFViwYIFpZsZvqOqqqpM08Dq9eCDD2bnnXd+z1+E3n777Tz88MPZZZddyjQZrB477rhjdttttwwcODD9+/fPI488kq233jqPPPJIvvSlL+Uf//hHuUeE1e6HP/xhTj311CxatCjrrbdejj/++Jxxxhlp0aJFuUeD1WLBggWprKwUyVhr7LDDDjnttNPypS99qcH2m2++ORdffHEeffTRMk3GR+GeZaw0b775ZoYNG5b27dunZcuWWXfddRs8YG2x22675fXXX3/P9nnz5mW33XYrw0Swel188cX5yU9+kr59++arX/1qtt566yTJbbfd5h41rFVmz56dSy65JD179swZZ5yRL33pSxk/fnwuvfTS3HzzzTnwwAPLPSKsUkuXLs0FF1yQDTbYIK1atcr06dOTJN/+9rfds4k13rPPPps+ffq8Z/u2226bZ599tgwTsTyc/81Kc9ppp+X+++/P1VdfncMPPzw/+tGP8r//+7/5yU9+4h5NrFXq6+uX+V9NX3vttbRs2bIME8Hq1bdv3/zzn/9MXV1dg/9YMmTIEGfRsFa4+eab88tf/jJ33313evbsma9//ev52te+1uBXAXfeeedsscUW5RsSVoPvfOc7ue6663LJJZfkuOOOK23faqutcvnll+eYY44p43SwalVWVmb27NnZeOONG2yfNWuWS/E/Bfy/ECvNH//4x1x//fXp27dvjjrqqHzhC19Ijx490rVr14wZMyaDBg0q94iwSn3xi19MklRUVOTII49s8MuXS5YsydNPP52dd965XOPBalVfX58pU6bkpZdeymGHHZbWrVunWbNmYhlrhaOOOiqHHnpoHnrooXz2s59d5prOnTvnrLPOWs2Twep1/fXX56c//Wn22GOPHH/88aXtW2+9dekeZrCm6t+/f84888z84Q9/SHV1dZJk7ty5+da3vpU999yzzNPxYcQyVprXX3+9VM2rqqpKl6F9/vOfzwknnFDO0WC1eOf/CNbX16d169Zp3rx5aV+zZs2y0047NfivqrCm+vvf/5699torM2fOzMKFC7PnnnumdevWufjii7Nw4cJcc8015R4RVqlZs2Z9aBhu3rx5zj333NU0EZTH//7v/y7zFy+XLl2axYsXl2EiWH2+//3vZ5dddknXrl2z7bbbJkmmTp2aDh065Fe/+lWZp+PDiGWsNBtvvHGmT5+ejTbaKJtvvnluuumm7LDDDvnjH//Y4LIDWFP98pe/TJJ069Ytp5xyiksuWWt94xvfyPbbb5+nnnoq7dq1K20/6KCDBGPWCu8OZX70iLVZz54986c//Sldu3ZtsP13v/tdKR7AmmqDDTbI008/nTFjxuSpp55K8+bNc9RRR+WrX/1qmjZtWu7x+BBiGSvNUUcdlaeeeiq77rprzjjjjOy333656qqrsnjx4vzgBz8o93iw2jhTgLXdn/70pzz88MNp1qxZg+3dunXL//7v/5ZpKlh93nzzzZx++um56aab8tprr71n/5IlS8owFax+55xzTgYPHpz//d//zdKlS3PzzTfn+eefz/XXX5/bb7+93OPBKteyZcsMGTKk3GOwAsQyVprhw4eX/rlfv375y1/+kilTpqRHjx7p3bt3GSeDVW/bbbf9yD+F/sQTT6ziaaC8li5duswY8I9//COtW7cuw0SwevnRI/iPAw44IH/84x9z/vnnp2XLljnnnHPSp0+f/PGPf3TPJtZIt912W/bee+80bdo0t9122weu3X///VfTVKyIivr6+vpyDwHwaXfeeed95LXOPGNNd8ghh6S6ujo//elP07p16zz99NNZf/31c8ABB2SjjTYqXbIMa6qNNtqo9KNHVVVVeeKJJ9KjR4/86le/yq9//evccccd5R4RgFWgUaNGqa2tTfv27dOoUaP3XVdRUeEs4084sYyV5qSTTkqPHj1y0kknNdh+1VVX5cUXX8zll19ensEAWK3+8Y9/ZMCAAamvr88LL7yQ7bffPi+88ELWW2+9PPjgg2nfvn25R4RVqlWrVnn22Wez0UYbZcMNN8zNN9+cHXbYIdOnT0+vXr0yf/78co8Iq8XGG2+cyZMnN7h/ZfKfXwTs06dP/va3v5VpMoAP9v6pE5bT73//+3zuc597z/add945v/vd78owEZTP3Llzc+211+bMM88s/TLsE0884X5NrBU23HDDPPXUU/nWt76V4cOHZ9ttt81FF12UJ598UihjrfDOjx4lKf3oURI/esRaZ8aMGcs8e2bhwoX+NxFrtMWLF2ePPfbICy+8UO5RWEHuWcZK89prr6W6uvo926uqqvLPf/6zDBNBeTz99NPp169fqqurM2PGjBx33HFp27Ztbr755sycOTPXX399uUeEVa5Jkyb52te+Vu4xoCz86BFru3ffq+nuu+9u8HeEJUuWZPz48enWrVsZJoPVo2nTpnn66afLPQYfg8swWWm22mqrHH/88Rk2bFiD7T/84Q9z9dVX59lnny3TZLB69evXL3369Mkll1yS1q1b56mnnsrGG2+chx9+OIcddlhmzJhR7hFhldpoo43St2/f7Lrrrtltt92y8cYbl3skKKu///3vfvSItco792qqqKjIf/91s2nTpunWrVsuvfTS7LvvvuUYD1aL4cOHp7Ky0g+7fEo5s4yVZsSIERk2bFheffXV7L777kmS8ePH59JLL3W/MtYqkydPzk9+8pP3bN9ggw1SW1tbholg9brwwgvz4IMP5uKLL85xxx2XDTbYILvuumt23XXX9O3bN5tsskm5R4RVasGCBVlnnXVKz7t27ZquXbuWcSJYvZYuXZok6d69eyZPnpz11luvzBPB6vf222/nF7/4Re69995st912admyZYP9zjT+ZBPLWGmOPvroLFy4MN/97ndzwQUXJEm6deuWq6++OkcccUSZp4PVp7KyMnV1de/Z/te//jXrr79+GSaC1etrX/ta6RLMWbNm5YEHHsjtt9+er3/961m6dKlff2KN16ZNm+ywww6lQLzzzjunefPm5R4LVrt37t0Ha6M///nP6dOnT5L//D3g3SoqKsoxEsvBZZisEq+++mqaN2+eVq1alXsUWO2OPfbYvPbaa7npppvStm3bPP3002ncuHEOPPDA7LLLLs60ZK3w73//OxMnTsyECRNy//3358knn8wWW2yRvn375rLLLiv3eLBKTZw4MQ8++GAmTJiQhx9+OG+//Xa23377Ujzbc889yz0irDJXXnllhgwZknXWWSdXXnnlB6496aSTVtNUAMtHLANYyebNm5cvfelLmTx5cubPn5/OnTuntrY2NTU1ueOOO95zCjasaXbeeecGcWzXXXfNLrvsknXXXbfco8Fq9/bbb5cuzx8zZoyzK1njde/ePY8//njatWuX7t27v++6ioqK/O1vf1uNk0F5vPjii3nppZeyyy67pHnz5qmvr3dm2aeAyzD5WPr06ZPx48dn3XXXzbbbbvuBX/onnnhiNU4G5VNdXZ1x48bloYceylNPPZX58+enT58+6devX7lHg9XiL3/5S1q2bJnNN988m2++ebbYYguhjLXOX//610yYMKH0WLhwYfbdd9/07du33KPBKvXuSy9dhsna7LXXXstXvvKV3H///amoqMgLL7yQjTfeOMccc0zWXXfdXHrppeUekQ8glvGxHHDAAamsrEySHHjggeUdBj4Bli5dmtGjR+fmm2/OjBkzUlFRke7du6djx47+KxJrjddeey3Tpk3LhAkTcvfdd+ess85Ks2bNSr+Oedxxx5V7RFilNthgg7z11lvp27dv+vbtm9NPPz29e/f2fwMA1iLDhw9P06ZNM3PmzGyxxRal7YccckhGjBghln3CuQyTlWLJkiV56KGH0rt377Rp06bc40BZ1NfXZ7/99ssdd9yRrbfeOptvvnnq6+vz3HPPZdq0adl///1z6623lntMWK3q6+szZcqUXHXVVS5BY62xzTbb5C9/+Uv69OlTCmaf//zn06JFi3KPBqvVkiVLMnr06IwfPz5z5swp/UrmO+67774yTQarXseOHXP33Xdn6623TuvWrfPUU09l4403zt/+9rf07t078+fPL/eIfABnlrFSNG7cOP37989zzz0nlrHWGj16dB588MGMHz8+u+22W4N99913Xw488MBcf/31fh2WNd4TTzxRuvRs4sSJeeONN9KrV6+ceOKJ2XXXXcs9HqxyU6dOzdy5c/Pggw/mgQceyLe+9a08++yz2WabbbLbbrvlu9/9brlHhNXiG9/4RkaPHp2BAwdmq622cnYla5U333xzmf+R5PXXXy9dncUnlzPLWGm23377XHzxxdljjz3KPQqURf/+/bP77rvnjDPOWOb+Cy+8MA888EDuvvvu1TwZrF5NmjTJtttum1133bV0c//q6upyjwVl8dprr2XChAn5wx/+kF//+tfOrmStst566+X666/PPvvsU+5RYLXbZ599st122+WCCy5I69at8/TTT6dr16459NBD/3979x5c85nHcfxzchETkQvN1Z0igohE1XbVqDSt7LilpWhL2OyuXXUrZtE2pbVUW7U60s6URlgsbYMMlmARkmXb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",
            "text/plain": [
              "<Figure size 1500x1000 with 1 Axes>"
            ]
          },
          "metadata": {},
          "output_type": "display_data"
        }
      ],
      "source": [
        "figure_2 = data.groupby(['airline', 'airline_sentiment']).size()\n",
        "figure_2.unstack().plot(kind='bar', stacked=True, figsize=(15,10))\n",
        "plt.show()"
      ]
    },
    {
      "cell_type": "code",
      "execution_count": 86,
      "metadata": {
        "colab": {
          "base_uri": "https://localhost:8080/"
        },
        "id": "VUa7VE2qNY50",
        "outputId": "49c818d7-2479-40ac-970e-76a8bb3337e3"
      },
      "outputs": [
        {
          "name": "stdout",
          "output_type": "stream",
          "text": [
            "airline         airline_sentiment\n",
            "American        negative             1960\n",
            "                neutral               463\n",
            "                positive              336\n",
            "Delta           negative              955\n",
            "                neutral               723\n",
            "                positive              544\n",
            "Southwest       negative             1186\n",
            "                neutral               664\n",
            "                positive              570\n",
            "US Airways      negative             2263\n",
            "                neutral               381\n",
            "                positive              269\n",
            "United          negative             2633\n",
            "                neutral               697\n",
            "                positive              492\n",
            "Virgin America  negative              181\n",
            "                neutral               171\n",
            "                positive              152\n",
            "dtype: int64\n"
          ]
        }
      ],
      "source": [
        "print(figure_2)"
      ]
    },
    {
      "cell_type": "markdown",
      "metadata": {
        "id": "uD07weQkNmOl"
      },
      "source": [
        "### **Last but not least, people complain for many reasons about their flights; 10 reasons to be specific**"
      ]
    },
    {
      "cell_type": "code",
      "execution_count": 87,
      "metadata": {
        "colab": {
          "base_uri": "https://localhost:8080/",
          "height": 659
        },
        "id": "XRrHtPB5Nc01",
        "outputId": "97ddd1db-4685-4c92-af2b-0a9594575d34"
      },
      "outputs": [
        {
          "data": {
            "image/png": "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wcFBu3fv1qRJkzRmzBgjaZeSkqJXX31VuXLl0u7duzV//nwNHjw4VdxOTk4KCwvTb7/9ppkzZ+rjjz/W9OnTU41t1apVWrt2rdauXatt27bpgw8+kKT7juHfIiMjdeTIEQ0cOFBWVqnTSXeXIb1+/boCAwOVO3du7d27V19//bUiIiLUp08fi/o//PCD/vzzT/3444+aNm2a3n//fTVr1ky5c+fW7t279dZbb6lHjx76/fffLa579913NXDgQP3yyy8KCAhQ8+bNdfny5TTf08TERFWqVEnfffedfv31V3Xv3l0dOnTQnj170qx/19SpU1W5cmX98ssv6tWrl3r27Kljx45JknFtRESEYmJi9M033+jOnTtq2bKlateurUOHDmnXrl3q3r27TCbTA/t5HCT0AAAAAAAAAABApli7dq0cHR2NV+vWrdN13aZNm3Tq1Cl99tlnKleunGrUqKHQ0NA064aEhKhp06YqVqyYRo8erbNnz+rkyZPKlSuXXFxcZDKZjNmBjo6O9+3z008/VePGjZU7d265ubkpMDDQmCFmbW0tNzc3SVK+fPnk4eEhFxcXubi4KFeuXLK3t7eYgThnzhxVqFBB48ePV/HixVWhQgV9+umn2rJli44fP270WbZsWb3//vvy8/NTx44dVblyZW3evFnSPwmjo0ePGvegVq1aGj9+fKq4hw8frmrVqsnLy0vNmzdXSEiIli1bZlEnJSVFYWFhKl26tGrWrKkOHToY/dxvDP924sQJSVLx4sXvew8l6YsvvlBiYqI+++wzlS5dWvXq1dOcOXO0ePFiXbx40ajn5uamWbNmyd/fX507d5a/v79u3Lih9957T35+fho6dKhy5cql7du3W7Tfp08ftWrVSiVKlNC8efPk4uJiMZvyXoUKFVJISIjKly+vokWLqm/fvmrUqFGq+/NvTZo0Ua9eveTr66vBgwcrb9682rJli6R/loaVpDx58sjDw0Nubm6Kj4/X1atX1axZM/n4+KhEiRIKCgpS4cKFH9jP48jxxFoGAAAAAAAAAADPlbp162revHnGsYODQ7quO3bsmDw9PeXh4WGUVa1aNc26ZcuWNX4uUKCAJCk2Nvahiad7JScnKzw8XDNnzjTK3nzzTYWEhGjkyJFpzkh7kIMHD2rLli1pJhBPnTqlYsWKpYr9bvyxsbGSpKioKHl6eqpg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6o39/fuqqqp07dq13tiaNWvy+9//vu79W2+9lTlz5uSCCy7IwQcfnL59+35ot+GOO+6Y5557LitXrlzneZJkzz33zPPPP59evXqlT58+9V7t27cv/Q+AjZpCDwAAAAAAKIslS5Zk1qxZ9V6vv/56vv3tb+f111/P6aefnhdffDG//OUvc/HFF2fkyJGprKzMjBkzMn78+Dz99NOZN29efvGLX2ThwoXp27dvkqRXr175wx/+kDlz5uR///d/P3Zn3Udl2HvvvdOuXbv8f//f/5dXX301t9xySyZOnFhv7emnn54bb7wxkyZNyssvv5zvfe97+cMf/lDvVqGnn356Lrnkkvzyl7/MnDlzcuaZZ+btt9+uO2aLLbbIlltumX//93/PK6+8koceeigjR46sd56vfe1rWbt2bU455ZTMnj07U6dOzQ9/+MMkqfuc4cOHZ9GiRTn22GPz1FNP5dVXX83UqVNz4oknfuJyk42PQg8AAAAAACiL3/72t9ljjz3qvcaOHZtPfepTue+++/Lkk09mt912y7e+9a2cdNJJueCCC5IkHTt2zCOPPJLDDjssn/70p3PBBRfk8ssvz+DBg5MkJ598cnbcccfstdde2WqrrfLYY4+VnKFz5875z//8z9x3333p379/fvazn2XMmDH11g4bNiyjR4/OOeeckz333DNz587NCSecUO9Zd6NGjcqxxx6b4447LtXV1enQoUMGDRpUd0xlZWVuvfXWzJw5M7vssktGjBiRf/3Xf613no4dO+aee+7JrFmzsvvuu+c73/lOLrrooiSp+5zu3bvnsccey5o1a3LooYemf//+Oeuss9KpU6dUVqp3mpuK2g/eMLYZWrp0aaqqqrJkyZJ07NixqePQQLN36tvgtX1fnF3GJAAAABufhv5O5fcpoFSuN/Dx3nnnncydOze9e/euVyLRdA455JB069Yt//Ef/7HO+bVr16Zv37456qij8t3vfrfB55k8eXJOPPHELFmyJJtttlmDP4fi+bi/1+vbUbVs7JAAAAAAAAAbgxUrVuT666/PoEGD0qJFi/zsZz/Lgw8+mAceeKDumD/96U+5//7788///M9ZuXJlrr322sydOzdf+9rXSjrXzTffnO222y6f+tSn8uyzz2bUqFE56qijlHmsk0IPAAAAAAAg7z2/7r777sv3v//9vPPOO9lxxx1zxx13ZODAgXXHVFZWZuLEiTnnnHNSW1ubXXbZJQ8++GDd8/7WV01NTS666KLU1NRk6623zle/+tV8//vfL/dXYhOh0AMAAAAAAEiy2Wab5cEHH/zYY3r06PGxz/BbX+edd17OO++8T/w5NA+emggAAAAAAAAFptADAAAAAACAAlPoAQAAAAAAQIEp9AAAAAAAAKDAFHoAAAAAAABQYAo9AAAAAAAAKDCFHgAAAAAA8IkdcMABOeuss5r0nL169cpVV121QTPAhtCyqQMAAAAAAAD/WLffzNqg56s5cPcNer5yeOqpp9K+ffumjgFlp9ADAAAAAAA2CVtttVVTR4BG4ZabAAAAAABAWb399ts57rjjssUWW6Rdu3YZPHhwXn755br5iRMnplOnTpk6dWr69u2bDh065Atf+ELefPPNumNWr16dM844I506dcqWW26ZUaNG5fjjj88RRxzxkef94C03Kyoq8pOf/CRf+cpX0q5du+ywww65++6766357//+7wwePDgdOnRI165d841vfCP/+7//Wzf/X//1X+nfv38222yzbLnllhk4cGCWL1/+yf+QoAQKPQAAAAAAoKxOOOGEPP3007n77rszffr01NbW5rDDDsu7775bd8yKFSvywx/+MP/xH/+RRx55JPPmzcs555xTN3/ppZdm8uTJuemmm/LYY49l6dKlueuuu0rOMnbs2Bx11FH5wx/+kMMOOyzDhg3LokWLkiSLFy/OQQcdlD322CNPP/10pkyZkvnz5+eoo45Kkrz55ps59thj881vfjOzZ8/Ob3/72xx55JGpra39ZH9AUCK33AQAAAAAAMrm5Zdfzt13353HHnssn/vc55IkkydPTo8ePXLXXXflq1/9apLk3XffzfXXX5/tt98+SXLaaadl3LhxdZ/zox/9KKNHj85XvvKVJMm1116b++67r+Q8J5xwQo499tgkyfjx43PNNdfkySefzBe+8IVce+212WOPPTJ+/Pi643/605+mR48eeemll7Js2bKsXr06Rx55ZHr27Jkk6d+/fwP+VOCTsUMPAAAAAAAom9mzZ6dly5bZe++968a23HLL7Ljjjpk9e3bdWLt27erKvCTZeuuts2DBgiTJkiVLMn/+/Hz2s5+tm2/RokUGDBhQcp5dd9217uf27dunY8eOded59tln85vf/CYdOnSoe+20005JkldffTW77bZbDj744PTv3z9f/epXc8MNN+Ttt98uOQN8Ugo9AAAAAABgg2vVqlW99xUVFY1yK8t1nWft2rVJkmXLluVLX/pSZs2aVe/18ssvZ//990+LFi3ywAMP5Ne//nX69euXH/3oR9lxxx0zd+7csueEj6PQAwAAAAAAyqZv375ZvXp1ZsyYUTf21ltvZc6cOenXr996fUZVVVW6du2ap556qm5szZo1+f3vf1/WrHvuuWeef/759OrVK3369Kn3at++fZL3CsB99903Y8eOzTPPPJPWrVvnzjvvLGsO+EcUegAAAAAAQNnssMMOOfzww3PyySfn0UcfzbPPPpuvf/3r+dSnPpXDDz98vT/n9NNPzyWXXJJf/vKXmTNnTs4888y8/fbbqaioKFvW4cOHZ9GiRTn22GPz1FNP5dVXX83UqVNz4oknZs2aNZkxY0bGjx+fp59+OvPmzcsvfvGLLFy4MH379i1bBlgfCj0AAAAAAKCsbrrppgwYMCBf/OIXU11dndra2tx3330fuv3lxxk1alSOPfbYHHfccamurk6HDh0yaNCgtG3btmw5u3fvnsceeyxr1qzJoYcemv79++ess85Kp06dUllZmY4dO+aRRx7JYYcdlk9/+tO54IILcvnll2fw4MFlywDro6K2MW5Iu5FZunRpqqqqsmTJknTs2LGp49BAs3dq+L+I6Pvi7H98EAAAwCasob9T+X0KKJXrDXy8d955J3Pnzk3v3r3LWlxtCtauXZu+ffvmqKOOyne/+92mjgPr7eP+Xq9vR9WysUMCAAAAAACU6k9/+lPuv//+/PM//3NWrlyZa6+9NnPnzs3Xvva1po4GG5xbbgIAAAAAAIVTWVmZiRMn5jOf+Uz23XffPPfcc3nwwQc9v45myQ49AAAAAACgcHr06JHHHnusqWNAIdihBwAAAAAAAAWm0AMAAAAAAIACU+gBAAAAAEDBrF27tqkjAGVSjr/PnqEHAAAAAAAF0bp161RWVuaNN97IVlttldatW6eioqKpYwENUFtbm1WrVmXhwoWprKxM69atG/xZCj0AAAAAACiIysrK9O7dO2+++WbeeOONpo4DlEG7du2y7bbbprKy4TfOVOgBAAAAAECBtG7dOttuu21Wr16dNWvWNHUc4BNo0aJFWrZs+Yl32ir0AAAAAACgYCoqKtKqVau0atWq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LvRuuumm8gZo2TLdunX70PiSJUty44035pZbbslBBx1Ud+6+ffvmiSeeyD777JP7778/L7zwQh588MF07do1u+++e7773e9m1KhRGTNmTFq3bl3WrAAAAAAAALChlXzLzfctXLgwjz76aB599NEsXLiwwQFefvnldO/ePdttt12GDRuWefPmJUlmzpyZd999NwMHDqw7dqeddsq2226b6dOnJ0mmT5+e/v37p2vXrnXHDBo0KEuXLs3zzz//kedcuXJlli5dWu8FAAAAAAAARVRyobd8+fJ885vfzNZbb539998/+++/f7p3756TTjopK1asKOmz9t5770ycODFTpkzJddddl7lz5+bzn/98/vKXv6SmpiatW7dOp06d6q3p2rVrampqkiQ1NTX1yrz359+f+yiXXHJJqqqq6l49evQoKTcAAAAAAABsKCUXeiNHjszDDz+ce+65J4sXL87ixYvzy1/+Mg8//HDOPvvskj5r8ODB+epXv5pdd901gwYNyn333ZfFixfn9ttvLzVWSUaPHp0lS5bUvV5//fVGPR8AAAAAAAA0VMmF3h133JEbb7wxgwcPTseOHdOxY8ccdthhueGGG/Jf//VfnyhMp06d8ulPfzqvvPJKunXrllWrVmXx4sX1jpk/f37dM/e6deuW+fPnf2j+/bmP0qZNm7rs778AAAAAAACgiEou9FasWPGh21wmSZcuXUq+5eYHLVu2LK+++mq23nrrDBgwIK1atcq0adPq5ufMmZN58+aluro6SVJdXZ3nnnsuCxYsqDvmgQceSMeOHdOvX79PlAUAAAAAAACKoORCr7q6OhdffHHeeeedurG//vWvGTt2bF3Rtr7OOeecPPzww3nttdfy+OOP5ytf+UpatGiRY489NlVVVTnppJMycuTI/OY3v8nMmTNz4oknprq6Ovvss0+S5NBDD02/fv3yjW98I88++2ymTp2aCy64IMOHD0+bNm1K/WoAAAAAAABQOC1LXXD11Vdn0KBB2WabbbLbbrslSZ599tm0bds2U6dOLemz/vznP+fYY4/NW2+9la222ir77bdfnnjiiWy11VZJkiuvvDKVlZUZOnRoVq5cmUGDBuXHP/5x3foWLVrk3nvvzamnnprq6uq0b98+xx9/fMaNG1fq1wIAAAAAAIBCKrnQ22WXXfLyyy9n8uTJefHFF5Mkxx57bIYNG5bNNtuspM+69dZbP3a+bdu2mTBhQiZMmPCRx/Ts2TP33XdfSecFAAAAAACAjUXJhV6StGvXLieffHK5swAAAAAAAAAfUPIz9CZNmpRf/epXde/PO++8dOrUKZ/73Ofypz/9qazhAAAAAAAAoLkrudAbP3583a01p0+fnmuvvTaXXXZZ/umf/ikjRowoe0AAAAAAAABozkq+5ebrr7+ePn36JEnuuuuu/J//839yyimnZN99980BBxxQ7nwAAAAAAADQrJW8Q69Dhw556623kiT3339/DjnkkCRJ27Zt89e//rW86QAAAAAAAKCZK3mH3iGHHJL/+3//b/bYY4+89NJLOeyww5Ikzz//fHr16lXufAAAAAAAANCslbxDb8KECamurs7ChQtzxx13ZMstt0ySzJw5M8cee2zZAwIAAAAAAEBzVvIOvU6dOuXaa6/90PjYsWPLEggAAAAAAAD4m5ILvfetWLEi8+bNy6pVq+qN77rrrp84FAAAAAAAAPCekgu9hQsX5oQTTsiUKVPWOb9mzZpPHAoAAAAAAAB4T8nP0DvrrLOyZMmSzJgxI5tttlmmTJmSSZMmZYcddsjdd9/dGBkBAAAAAACg2Sp5h95DDz2UX/7yl9lrr71SWVmZnj175pBDDknHjh1zySWXZMiQIY2REwAAAAAAAJqlknfoLV++PF26dEmSbLHFFlm4cGGSpH///vn9739f3nQAAAAAAADQzJVc6O24446ZM2dOkmS33XbLv/3bv+V//ud/cv3112frrbcue0AAAAAAAABozkq+5eaZZ56ZN998M0ly8cUX5wtf+EImT56c1q1bZ+LEieXOBwAAAAAAAM1ayYXe17/+9bqfBwwYkD/96U958cUXs+222+af/umfyhoOAAAAAAAAmruSb7n5vlWrVmXOnDlp3bp19txzT2UeAAAAAAAANIKSC70VK1bkpJNOSrt27bLzzjtn3rx5SZLTTz89P/jBD8oeEAAAAAAAAJqzkgu90aNH59lnn81vf/vbtG3btm584MCBue2228oaDgAAAAAAAJq7kp+hd9ddd+W2227LPvvsk4qKirrxnXfeOa+++mpZwwEAAAAAAEBzV/IOvYULF6ZLly4fGl++fHm9gg8AAAAAAAD45Eou9Pbaa6/86le/qnv/fon3k5/8JNXV1eVLBgAAAAAAAJR+y83x48dn8ODBeeGFF7J69epcffXVeeGFF/L444/n4YcfboyMAAAAAAAA0GyVvENvv/32y7PPPpvVq1enf//+uf/++9OlS5dMnz49AwYMaIyMAAAAAAAA0GyVtEPv3Xffzb/8y7/kwgsvzA033NBYmQAAAAAAAID/p6Qdeq1atcodd9zRWFkAAAAAAACADyj5lptHHHFE7rrrrkaIAgAAAAAAAHxQSbfcTJIddtgh48aNy2OPPZYBAwakffv29ebPOOOMsoUDAAAAAACA5q7kQu/GG29Mp06dMnPmzMycObPeXEVFhUIPAAAAAAAAyqjkQm/u3LmNkQMAAAAAAABYh5KfoQcAAAAAAABsOAo9AAAAAAAAKDCFHgAAAAAAABSYQg8AAAAAAAAKTKEHAAAAAAAABdagQu93v/tdvv71r6e6ujr/8z//kyT5j//4jzz66KNlDQcAAAAAAADNXcmF3h133JFBgwZls802yzPPPJOVK1cmSZYsWZLx48eXPSAAAAAAAAA0ZyUXet/73vdy/fXX54YbbkirVq3qxvfdd9/8/ve/L2s4AAAAAAAAaO5KLvTmzJmT/fff/0PjVVVVWbx4cTkyAQAAAAAAAP9PyYVet27d8sorr3xo/NFHH812221XllAAAAAAAADAe0ou9E4++eSceeaZmTFjRioqKvLGG29k8uTJOeecc3Lqqac2RkYAAAAAAABotlqWuuD888/P2rVrc/DBB2fFihXZf//906ZNm5xzzjk5/fTTGyMjAAAAAAAANFslF3oVFRX5zne+k3PPPTevvPJKli1bln79+qVDhw6NkQ8AAAAAAACatZJvufmf//mfWbFiRVq3bp1+/frls5/9rDIPAAAAAAAAGknJO/RGjBiRb33rW/nyl7+cr3/96xk0aFBatGjRGNkAAAAAymbMmDEbdB0AAJRLyTv03nzzzdx6662pqKjIUUcdla233jrDhw/P448/3hj5AAAAAAAAoFkrudBr2bJlvvjFL2by5MlZsGBBrrzyyrz22ms58MADs/322zdGRgAAAAAAAGi2Sr7l5t9r165dBg0alLfffjt/+tOfMnv27HLlAgAAAAAAANKAHXpJsmLFikyePDmHHXZYPvWpT+Wqq67KV77ylTz//PPlzgcAAAAAAADNWsk79I455pjce++9adeuXY466qhceOGFqa6uboxsAAAAAAAA0OyVXOi1aNEit99+ewYNGpQWLVo0RiYAAAAAAADg/ym50Js8eXJj5AAAAAAAAADWYb0KvWuuuSannHJK2rZtm2uuueZjjz3jjDPKEgwAAAAAAABYz0LvyiuvzLBhw9K2bdtceeWVH3lcRUWFQg8AAAAAAADKaL0Kvblz567zZwAAAAAAAKBxVZa6YNy4cVmxYsWHxv/6179m3LhxZQkFAAAAAAAAvKfkQm/s2LFZtmzZh8ZXrFiRsWPHliUUAAAAAAAA8J6SC73a2tpUVFR8aPzZZ59N586dyxIKAAAAAAAAeM96PUMvSbbYYotUVFSkoqIin/70p+uVemvWrMmyZcvyrW99q1FCAgAAAAAAQHO13oXeVVddldra2nzzm9/M2LFjU1VVVTfXunXr9OrVK9XV1Y0SEgAAAAAAAJqr9S70jj/++CRJ796987nPfS6tWrVqtFAAAAAAAADAe9a70HvfP//zP9f9/M4772TVqlX15jt27PjJUwEAAAAAAABJkspSF6xYsSKnnXZaunTpkvbt22eLLbao9wIAAAAAAADKp+RC79xzz81DDz2U6667Lm3atMlPfvKTjB07Nt27d8/NN9/cGBkBAAAAAACg2Sr5lpv33HNPbr755hxwwAE58cQT8/nPfz59+vRJz549M3ny5AwbNqwxcgIAAAAAAECzVPIOvUWLFmW77bZL8t7z8hYtWpQk2W+//fLII4+UNx0AAAAAAAA0cyUXetttt13mzp2bJNlpp51y++23J3lv516nTp3KGg4AAAAAAACau5ILvRNPPDHPPvtskuT888/PhAkT0rZt24wYMSLnnntu2QMCAAAAAABAc1byM/RGjBhR9/PAgQPz4osvZubMmenTp0923XXXsoYDAAAAAACA5q7kQu+DevbsmZ49e5YjCwAAAAAAAPABJRd611xzzTrHKyoq0rZt2/Tp0yf7779/WrRo8YnDAQAAAAAAQHNXcqF35ZVXZuHChVmxYkW22GKLJMnbb7+ddu3apUOHDlmwYEG22267/OY3v0mPHj3KHhgAAAAAAACak8pSF4wfPz6f+cxn8vLLL+ett97KW2+9lZdeeil77713rr766sybNy/dunWr96w9AAAAAAAAoGFK3qF3wQUX5I477sj2229fN9anT5/88Ic/zNChQ/PHP/4xl112WYYOHVrWoAAAAAAAANAclbxD780338zq1as/NL569erU1NQkSbp3756//OUvnzwdAAAAAAAANHMlF3oHHnhg/uVf/iXPPPNM3dgzzzyTU089NQcddFCS5Lnnnkvv3r3LlxIAAAAAAACaqZILvRtvvDGdO3fOgAED0qZNm7Rp0yZ77bVXOnfunBtvvDFJ0qFDh1x++eVlDwsAAAAAAADNTcnP0OvWrVseeOCBvPjii3nppZeSJDvuuGN23HHHumMOPPDA8iUEAAAAAACAZqzkQu992223XSoqKrL99tunZcsGfwwAAAAAAADwMUq+5eaKFSty0kknpV27dtl5550zb968JMnpp5+eH/zgB2UPCAAAAAAAAM1ZyYXe6NGj8+yzz+a3v/1t2rZtWzc+cODA3HbbbWUNBwAAAAAAAM1dyffKvOuuu3Lbbbdln332SUVFRd34zjvvnFdffbWs4QAAAAAAAKC5K3mH3sKFC9OlS5cPjS9fvrxewQcAAAAAAAB8ciUXenvttVd+9atf1b1/v8T7yU9+kurq6vIlAwAAAAAAAEq/5eb48eMzePDgvPDCC1m9enWuvvrqvPDCC3n88cfz8MMPN0ZGAAAAAAAAaLZK3qG33377ZdasWVm9enX69++f+++/P126dMn06dMzYMCAxsgIAAAAAAAAzVbJO/SSZPvtt88NN9xQ7iwAAAAAAADAB5S8Qw8AAAAAAADYcNZ7h15lZWUqKio+9piKioqsXr36E4cCAAAAAAAA3rPehd6dd975kXPTp0/PNddck7Vr15YlFAAAAAAAAPCe9S70Dj/88A+NzZkzJ+eff37uueeeDBs2LOPGjStrOAAAAAAAAGjuGvQMvTfeeCMnn3xy+vfvn9WrV2fWrFmZNGlSevbsWe58AAAAAAAA0KyVVOgtWbIko0aNSp8+ffL8889n2rRpueeee7LLLrs0Vj4AAAAAAABo1tb7lpuXXXZZLr300nTr1i0/+9nP1nkLTgAAAAAAAKC81rvQO//887PZZpulT58+mTRpUiZNmrTO437xi1+ULRwAAAAAAAA0d+td6B133HGpqKhozCwAAAAAAADAB6x3oTdx4sRGjAEAAAAAAACsS2VTBwAAAAAAAAA+WmEKvR/84AepqKjIWWedVTf2zjvvZPjw4dlyyy3ToUOHDB06NPPnz6+3bt68eRkyZEjatWuXLl265Nxzz83q1as3cHoAAAAAAABoHIUo9J566qn827/9W3bdddd64yNGjMg999yTn//853n44Yfzxhtv5Mgjj6ybX7NmTYYMGZJVq1bl8ccfz6RJkzJx4sRcdNFFG/orAAAAAAAAQKNo8kJv2bJlGTZsWG644YZsscUWdeNLlizJjTfemCuuuCIHHXRQBgwYkJtuuimPP/54nnjiiSTJ/fffnxdeeCH/+Z//md133z2DBw/Od7/73UyYMCGrVq1qqq8EAAAAAAAAZbNehd6ee+6Zt99+O0kybty4rFixomwBhg8fniFDhmTgwIH1xmfOnJl333233vhOO+2UbbfdNtOnT0+STJ8+Pf3790/Xrl3rjhk0aFCWLl2a559//iPPuXLlyixdurTeCwAAAAAAAIpovQq92bNnZ/ny5UmSsWPHZtmyZWU5+a233prf//73ueSSSz40V1NTk9atW6dTp071xrt27Zqampq6Y/6+zHt//v25j3LJJZekqqqq7tWjR49P+E0AAAAAAACgcbRcn4N23333nHjiidlvv/1SW1ubH/7wh+nQocM6j13f59e9/vrrOfPMM/PAAw+kbdu265+4DEaPHp2RI0fWvV+6dKlSDwAAAAAAgEJar0Jv4sSJufjii3PvvfemoqIiv/71r9Oy5YeXVlRUrHehN3PmzCxYsCB77rln3diaNWvyyCOP5Nprr83UqVOzatWqLF68uN4uvfnz56dbt25Jkm7duuXJJ5+s97nz58+vm/sobdq0SZs2bdYrJwAAAAAAADSl9Sr0dtxxx9x6661JksrKykybNi1dunT5RCc++OCD89xzz9UbO/HEE7PTTjtl1KhR6dGjR1q1apVp06Zl6NChSZI5c+Zk3rx5qa6uTpJUV1fn+9//fhYsWFCX54EHHkjHjh3Tr1+/T5QPAAAAAAAAimC9Cr2/t3bt2rKcePPNN88uu+xSb6x9+/bZcsst68ZPOumkjBw5Mp07d07Hjh1z+umnp7q6Ovvss0+S5NBDD02/fv3yjW98I5dddllqampywQUXZPjw4XbgAQAAAAAAsEkoudBLkldffTVXXXVVZs+enSTp169fzjzzzGy//fZlDXfllVemsrIyQ4cOzcqVKzNo0KD8+Mc/rptv0aJF7r333px66qmprq5O+/btc/zxx2fcuHFlzQEAAAAAAABNpeRCb+rUqfnyl7+c3Xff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mThxYi666KKm+EoAAAAAAABQVi2b8uRTpkyp937ixInp0qVLZs6cmf333z9LlizJjTfemFtuuSUHHXRQkuSmm25K375988QTT2SfffbJ/fffnxdeeCEPPvhgunbtmt133z3f/e53M2rUqIwZMyatW7duiq8GAAAAAAAAZVGoZ+gtWbIkSdK5c+ckycyZM/Puu+9m4MCBdcfstNNO2XbbbTN9+vQkyfTp09O/f/907dq17phBgwZl6dKlef7559d5npUrV2bp0qX1XgAAAAAAAFBEhSn01q5dm7POOiv77rtvdtlllyRJTU1NWrdunU6dOtU7tmvXrqmpqak75u/LvPfn359bl0suuSRVVVV1rx49epT52wAAAAAAAEB5NOktN//e8OHD89///d959NFHG/1co0ePzsiRI+veL126VKkHwHqbvVPfBq/t++LsMiYBAAAAAJqDQhR6p512Wu6999488sgj2WabberGu3XrllWrVmXx4sX1dunNnz8/3bp1qzvmySefrPd58+fPr5tblzZt2qRNmzZl/hZ8yJiqhq3rvW15cwAAAAAAAGzEmvSWm7W1tTnttNNy55135qGHHkrv3r3rzQ8YMCCtWrXKtGnT6sbmzJmTefPmpbq6OklSXV2d5557LgsWLKg75oEHHkjHjh3Tr1+/DfNFAAAAAAAAoJE06Q694cOH55Zbbskvf/nLbL755nXPvKuqqspmm22WqqqqnHTSSRk5cmQ6d+6cjh075vTTT091dXX22WefJMmhhx6afv365Rvf+EYuu+yy1NTU5IILLsjw4cPtwgMAAAAAAGCj16SF3nXXXZckOeCAA+qN33TTTTnhhBOSJFdeeWUqKyszdOjQrFy5MoMGDcqPf/zjumNbtGiRe++9N6eeemqqq6vTvn37HH/88Rk3btyG+hoAAAAAAADQaJq00Kutrf2Hx7Rt2zYTJkzIhAkTPvKYnj175r777itnNAAAAAAAACiEJn2GHgAAAAAAAPDxFHoAAAAAAABQYAo9AAAAAAAAKDCFHgAAAAAAABSYQg8AAAAAAAAKrGVTBwAAAADKp/+k/g1ad3uZcwAAAOVjhx4AAAAAAAAUmEIPAAAAAAAACswtNwHY+I2pauC6JeXNAQAAAADQCOzQAwAAAAAAgAJT6AEAAAAAAECBKfQAAAAAAACgwBR6AAAAAAAAUGAtmzoAAAAAALDx6T+pf4PW3V7mHADQHNihBwAAAAAAAAWm0AMAAAAAAIACU+gBAAAAAABAgSn0AAAAAAAAoMAUegAAAAAAAFBgCj0AAAAAAAAoMIUeAAAAAAAAFJhCDwAAAAAAAApMoQcAAAAAAAAFptADAAAAAACAAlPoAQAAAAAAQIEp9AAAAAAAAKDAFHoAAAAAAABQYAo9AAAAAAAAKLCWTR0AAAAAAKCxXH70Fxu89uzb7i1jEgBoODv0AAAAAAAAoMAUegAAAAAAAFBgCj0AAAAAAAAoMIUeAAAAAAAAFJhCDwAAAAAAAAqsZVMHAACATV3/Sf0bvPb2MuYAAAAANk526AEAAAAAAECBKfQAAAAAAACgwNxyEwAA1teYqoat671teXMAAAAAzYodegAAAAAAAFBgCj0AAAAAAAAoMIUeAAAAAAAAFJhCDwAAAAAAAApMoQcAAAAAAAAF1rKpAwAAAAAU2bSHtm/QuoMPerXMSQAAaK7s0AMAAAAAAIACs0MPAABoMmPGjGmStQAAALAxsUMPAAAAAAAACkyhBwAAAAAAAAXmlpvQDDT0Ae6Jh7gDAAAAAEBTs0MPAAAAAAAACkyhBwAAAAAAAAWm0AMAAAAAAIACU+gBAAAAAABAgSn0AAAAAAAAoMBaNnUAAAAAAIAi+vP5v2vYwrblzQEAdugBAAAAAABAgSn0AAAAAAAAoMAUegAAAAAAAFBgCj0AAAAAAAAoMIUeAAAAAAAAFJhCDwAAAAAAAApMoQcAAAAAAAAFptADAAAAAACAAlPoAQAAAAAAQIEp9AAAAAAAAKDAFHoAAAAAAABQYAo9AAAAAAAAKDCFHgAAAAAAABSYQg8AAAAAAAAKrGVTB4Dm6M/n/65hC9uWNwcAAAAAAFB8dugBAAAAAABAgSn0AAAAAAAAoMAUegAAAAAAAFBgCj0AAAAAAAAoMIUeAAAAAAAAFJhCDwAAAAAAAAqsZVMHAAAAAJqfy4/+YoPWnX3bvWVOAgAAxafQAwAAADYafz7/dw1f3LZ8OQAAYENyy00AAAAAAAAoMIUeAAAAAAAAFJhCDwAAAAAAAApMoQcAAAAAAAAFptADAAAAAACAAlPoAQAAAAAAQIEp9AAAAAAAAKDAFHoAAAAAAABQYAo9AAAAAAAAKDCFHgAAAAAAABSYQg8AAAAAAAAKTKEHAAAAAAAABabQAwAAAAAAgAJT6AEAAAAAAECBKfQAAAAAAACgwBR6AAAAAAAAUGAKPQAAAAAAACgwhR4AAAAAAAAUmEIPAAAAAAAACqxlU578kUceyb/+679m5syZefPNN3PnnXfmiCOOqJuvra3NxRdfnBtuuCGLFy/Ovvvum+uuuy477LBD3TGLFi3K6aefnnvuuSeVlZUZOnRorr766nTo0KEJvhEAAAD8Ta/zf9Wgda+1LXMQAABgo9akO/SWL1+e3XbbLRMmTFjn/GWXXZZrrrkm119/fWbMmJH27dtn0KBBeeedd+qOGTZsWJ5//vk88MADuffee/PII4/klFNO2VBfAQAAAAAAABpVk+7QGzx4cAYPHrzOudra2lx11VW54IILcvjhhydJbr755nTt2jV33XVXjjnmmMyePTtTpkzJU089lb322itJ8qMf/SiHHXZYfvjDH6Z79+4b7LsAAAAAAABAYyjsM/Tmzp2bmpqaDBw4sG6sqqoqe++9d6ZPn54kmT59ejp16lRX5iXJwIEDU1lZmRkzZnzkZ69cuTJLly6t9wIAAAAAAIAiKmyhV1NTkyTp2rVrvfGuXbvWzdXU1KRLly715lu2bJnOnTvXHbMul1xySaqqqupePXr0KHN6AAAAAAAAKI/CFnqNafTo0VmyZEnd6/XXX2/qSAAAAAAAALBOhS30unXrliSZP39+vfH58+fXzXXr1i0LFiyoN7969eosWrSo7ph1adOmTTp27FjvBQAAAAAAAEVU2EKvd+/e6datW6ZNm1Y3tnTp0syYMSPV1dVJkurq6ixevDgzZ86sO+ahhx7K2rVrs/fee2/wzAAAAAAAAFBuLZvy5MuWLcsrr7xS937u3LmZNWtWOnfunG233TZnnXVWvve972WHHXZI7969c+GFF6Z79+454ogjkiR9+/bNF77whZx88sm5/vrr8+677+a0007LMccck+7duzfRtwIAAAAAAIDyadJC7+mnn86BBx5Y937kyJFJkuOPPz4TJ07Meeedl+XLl+eUU07J4sWLs99++2XKlClp27Zt3ZrJkyfntNNOy8EHH5zKysoMHTo011xzzQb/LgAAAAAAANAYmrTQO+CAA1JbW/uR8xUVFRk3blzGjRv3kcd07tw5t9xyS2PEAwAAAAAAgCZX2GfoAQAAAAAAAAo9AAAAAAAAKDSFHgAAAAAAABSYQg8AAAAAAAAKrGVTBwAAgA2t1/m/atC619qWOQifyLSHtm/QuoMPerXMSQAAAKBx2aEHAAAAAAAABabQAwAAAAAAgAJzy03+Ibek+miXH/3FBq07uveoMicBAAAAAAA2VXboAQAAAAAAQIEp9AAAAAAAAKDAFHoAAAAAAABQYAo9AAAAAAAAKDCFHgAAAAAAABSYQg8AAAAAAAAKTKEHAAAAAAAABabQAwAAAAAAgAJT6AEAAAAAAECBKfQAAAAAAACgwBR6AAAAAAAAUGAKPQAAAAAAACgwhR4AAAAAAAAUmEIPAAAAAAAACkyhBwAAAAAAAAWm0AMAAAAAAIACU+gBAAAAAABAgSn0AAAAAAAAoMAUegAAAAAAAFBgCj0AAAAAAAAoMIUeAAAAAAAAFJhCDwAAAAAAAApMoQcAAAAAAAAFptADAAAAAACAAmvZ1AEA4H29zv9Vg9a91rbMQQAAAAAACsQOPQAAAAAAACgwhR4AAAAAAAAUmEIPAAAAAAAACswz9AAAgE/sz+f/rmELPQcVAAAA/iGFHgBsBC4/+osNWnf2bfeWOQkAAADAxmH2Tn0btK7vi7PLnAQ+ObfcBAAAAAAAgAJT6AEAAAAAAECBueUmAFBW0x7avkHrDj7o1TInAQAAAIBNgx16AAAAAAAAUGAKPQAAAAAAACgwhR4AAAAAAAAUmEIPAAAAAAAACkyhBwAAAAAAAAWm0AMAAAAAAIACa9nUAQCgqfSf1L9B624vcw4AAAAAgI+j0AMAAABoBN1+M6tB62oO3L2sOQAA2Pi55SYAAAAAAAAUmB16AAAAAAAbMTuCATZ9dugBAAAAAABAgSn0AAAAAAAAoMAUegAAAAAAAFBgnqEHAJuwP5//u4YtbFveHAAAAABAw9mhBwAAAAAAAAWm0AMAAAAAAIACU+gBAAAAAABAgSn0AAAAAAAAoMAUegAAAAAAAFBgCj0AAAAAAAAosJZNHQAAACiOy4/+YoPWHd17VJmTAAAAAO+zQw8AAAAAAAAKTKEHAAAAAAAABabQAwAAAAAAgALzDD3gY3X7zawGras5cPey5gAAAAAAgObKDj0AAAAAAAAoMIUeAAAAAAAAFJhCDwAAAAAAAApMoQcAAAAAAAAF1rKpAwAAAGxI3X4zq0Hrag7cvaw5AAAAYH0p9AAAAAAAAJrQn8//XYPWbfODz5c5CUXllpsAAAAAAABQYAo9AAAAAAAAKDCFHgAAAAAAABSYQg8AAAAAAAAKTKEHAAAAAAAABabQAwAAAAAAgAJr2dQBAAAAAAD+kQnfeqipIwCf1JiqBq5bUt4csBGyQw8AAAAAAAAKTKEHAAAAAAAABeaWmwAAAAAAwHrrdf6vGrTutbZlDgLNiEIPAAAAAAAorP6T+jdo3e1lzgFNSaEHAAAAAACwERozZswGXUfT8Qw9AAAAAAAAKDCFHgAAAAAAABSYQg8AAAAAAAAKzDP0AIBC6PabWQ1aV3Pg7mXNAZuKCd96qKkjAAAAAGVihx4AAAAAAAAUmB16EP+CHQAAAAAAKC6FHgBsQP4BAQCwqfHfNwAA0PjcchMAAAAAAAAKTKEHAAAAAAAABabQAwAAAAAAgAJT6AEAAAAAAECBKfQAAAAAAACgwFo2dQAAAAAAAIBNweVHf7FB647uParMST7etIe2b9C6gw96tcxJWF926AEAAAAAAECBbTI79CZMmJB//dd/TU1NTXbbbbf86Ec/ymc/+9mmjgUAAAAAAGxEJnzroaaOAB+ySRR6t912W0aOHJnrr78+e++9d6666qoMGjQoc+bMSZcuXZo6HgAAAAAAwEav229mNXhtzYG7ly1Hc7RJ3HLziiuuyMknn5wTTzwx/fr1y/XXX5927drlpz/9aVNHAwAAAAAAgE9ko9+ht2rVqsycOTOjR4+uG6usrMzAgQMzffr0da5ZuXJlVq5cWfd+yZIlSZKlS5c2btiN1NqVKxq0bmlFbYPWrfnrmgatW7amYeuS5K+rljdo3cp3323Qur+sbOD5Klb+44PWYfnytQ1alyRrK5Y1aJ2/TzSE681H21iuN0nDrzmuN2xIG8v1Jmn4Ncf15qO53rAhbejrTbLh/xtnY7neJBv+dyrXGzakhl5vko3nd6oNfb1JNp7/h+N6w4a2sfxOtaGvN8nG8zvVhr7eJK45H+X9P5fa2o//+1FR+4+OKLg33ngjn/rUp/L444+nurq6bvy8887Lww8/nBkzZnxozZgxYzJ27NgNGRMAAAAAAADW6fXXX88222zzkfMb/Q69hhg9enRGjhxZ937t2rVZtGhRttxyy1RUVDRhMjYmS5cuTY8ePfL666+nY8eOTR0H2IS53gAbiusNsKG43gAbiusNsCG55tAQtbW1+ctf/pLu3bt/7HEbfaH3T//0T2nRokXmz59fb3z+/Pnp1q3bOte0adMmbdq0qTfWqVOnxorIJq5jx44uzsAG4XoDbCiuN8CG4noDbCiuN8CG5JpDqaqqqv7hMZUbIEejat26dQYMGJBp06bVja1duzbTpk2rdwtOAAAAAAAA2Bht9Dv0kmTkyJE5/vjjs9dee+Wzn/1srrrqqixfvjwnnnhiU0cDAAAAAACAT2STKPSOPvroLFy4MBdddFFqamqy++67Z8qUKenatWtTR2MT1qZNm1x88cUfun0rQLm53gAbiusNsKG43gAbiusNsCG55tCYKmpra2ubOgQAAAAAAACwbhv9M/QAAAAAAABgU6bQAwAAAAAAgAJT6AEAAAAAAECBKfQAAAAAAACgwBR6AAAAwAa3ePHipo4AAAAbjZZNHQAAAGg6N998c44++ui0adOm3viqVaty66235rjjjmuiZMCm5NJLL02vXr1y9NFHJ0mOOuqo3HHHHenWrVvuu+++7Lbbbk2cEACgYf785z/n7rvvzrx587Jq1ap6c1dccUUTpWJTVFFbW1vb1CFgYzB//vycc845mTZtWhYsWJAP/tVZs2ZNEyUDAGi4Fi1a5M0330yXLl3qjb/11lvp0qWL/8YByqJ3796ZPHlyPve5z+WBBx7IUUcdldtuuy2333575s2bl/vvv7+pIwIAlGzatGn58pe/nO222y4vvvhidtlll7z22mupra3NnnvumYceeqipI7IJsUMP1tMJJ5yQefPm5cILL8zWW2+dioqKpo4EbMLWrFmTK6+8su5/cn3wX3gtWrSoiZIBm5ra2tp1/nfNn//851RVVTVBImBTVFNTkx49eiRJ7r333hx11FE59NBD06tXr+y9995NnA7YVNx9993rfeyXv/zlRkwCNBejR4/OOeeck7Fjx2bzzTfPHXfckS5dumTYsGH5whe+0NTx2MQo9GA9Pfroo/nd736X3XffvamjAM3A2LFj85Of/CRnn312LrjggnznO9/Ja6+9lrvuuisXXXRRU8cDNgF77LFHKioqUlFRkYMPPjgtW/7tV4M1a9Zk7ty5fgEFymaLLbbI66+/nh49emTKlCn53ve+l+S9f1RgJzBQLkcccUS99xUVFfXusPT3/4jJtQcoh9mzZ+dnP/tZkqRly5b561//mg4dOmTcuHE5/PDDc+qppzZxQjYlCj1YTz169PjQbTYBGsvkyZNzww03ZMiQIRkzZkyOPfbYbL/99tl1113zxBNP5IwzzmjqiMBG7v3/4TVr1qwMGjQoHTp0qJtr3bp1evXqlaFDhzZROmBTc+SRR+ZrX/tadthhh7z11lsZPHhwkuSZZ55Jnz59mjgdsKlYu3Zt3c8PPvhgRo0alfHjx6e6ujpJMn369FxwwQUZP358U0UENjHt27evu6vS1ltvnVdffTU777xzkuR///d/mzIamyCFHqynq666Kueff37+7d/+Lb169WrqOMAmrqamJv3790+SdOjQIUuWLEmSfPGLX8yFF17YlNGATcTFF1+cJOnVq1eOOeaYtGnTpokTAZuyK6+8Mr169crrr7+eyy67rO4fEbz55pv59re/3cTpgE3RWWedleuvvz777bdf3digQYPSrl27nHLKKZk9e3YTpgM2Ffvss08effTR9O3bN4cddljOPvvsPPfcc/nFL36RffbZp6njsYlR6MF6Ovroo7NixYpsv/32adeuXVq1alVv3vOsgHLaZptt8uabb2bbbbfN9ttvn/vvvz977rlnnnrqKf/THSirgw46KAsXLsw222yTJHnyySdzyy23pF+/fjnllFOaOB2wqVi1alXOOeecD42PGDGiCdIAzcGrr76aTp06fWi8qqoqr7322gbPA2yarrjiiixbtizJe49PWbZsWW677bbssMMOueKKK5o4HZuailr3EIT1MmnSpI+dP/7/b+/Oo6qq9/+Pvw4IKKOaomECIspg4pBZaSkOOOWAZpojKtngdSi11PzaoGXaFZsssyuCkNchJVO/hpWKOJZJgpamOKSpmEmoaCDC+f1xV+d3+UKGimzZPB9rnbXO/nz2PvvF+eMsznl/hoiIMkoCoCKYPHmy3N3d9dJLL2n58uUaPHiwfH19deLECT3//POaNWuW0REBmMQjjzyip556SkOGDFFGRoYaNmyoe++9V4cPH9aYMWPYtxNAqXB1dVW/fv00YsSIQrNlAOB2adOmjSpXrqz4+HjVqlVLknT27FkNHTpUOTk52rJli8EJAQC4MRT0AAAoB3bt2qUdO3aoQYMG6tGjh9FxAJhItWrVtGvXLgUEBOi9997T8uXLtX37dn355Zd65plndPToUaMjAjCB1atXKzY2VuvXr5evr69GjBihoUOHysvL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",
            "text/plain": [
              "<Figure size 2200x1200 with 1 Axes>"
            ]
          },
          "metadata": {},
          "output_type": "display_data"
        }
      ],
      "source": [
        "negative_reasons = data.groupby('airline')['negativereason'].value_counts(ascending=True)\n",
        "negative_reasons.groupby(['airline','negativereason']).sum().unstack().plot(kind='bar',figsize=(22,12))\n",
        "plt.xlabel('Airline Company')\n",
        "plt.ylabel('Number of Negative reasons')\n",
        "plt.title(\"The number of the count of negative reasons for airlines\")\n",
        "plt.show()"
      ]
    },
    {
      "cell_type": "markdown",
      "metadata": {
        "id": "EgoOpCRwOQjD"
      },
      "source": [
        "### What are the reasons for negative sentimental tweets for each airline ?"
      ]
    },
    {
      "cell_type": "markdown",
      "metadata": {
        "id": "gItQ7h-COYpY"
      },
      "source": [
        "We will explore the negative reason column of our dataframe to extract conclusions about negative sentiments in the tweets by the customers"
      ]
    },
    {
      "cell_type": "code",
      "execution_count": 88,
      "metadata": {
        "colab": {
          "base_uri": "https://localhost:8080/",
          "height": 1000
        },
        "id": "8cnfjR3SNrnt",
        "outputId": "4229a901-507f-44d4-d781-c608231164cc"
      },
      "outputs": [
        {
          "data": {
            "image/png": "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SsKhQ4cKlCklJQUWFhZITk7mJTMiIiItUZjPb9msQ5SZmYk//vgDaWlp8PLywqVLl/DmzRt4e3uL51SqVAkODg4IDg4GAAQHB8PT01MshgDAx8cHKSkpYi9TcHCw2mNkn5P9GDl5/fo1UlJS1G5ERESkuyQviK5du4YSJUrA0NAQQ4YMwe7du+Hh4YHY2FgYGBjA0tJS7XxbW1vExsYCAGJjY9WKoezj2cfyOiclJQUvX77MMdPs2bNhYWEh3jjlnoiISLdJXhBVrFgRV69exfnz5zF06FD06dMHN2/elDTThAkTkJycLN5iYmIkzUNERESfluTT7g0MDODm5gYAqFWrFi5cuIDFixeja9euSE9PR1JSklovUVxcHOzs7AAAdnZ2CAkJUXu87Flo757z/sy0uLg4mJubw9jYOMdMhoaGMDQ0/CjPj4iIiORP8h6i92VlZeH169eoVasWihcvjmPHjonHbt++jejoaHh5eQEAvLy8cO3aNcTHx4vnHDlyBObm5vDw8BDPefcxss/JfgwiIiIiSXuIJkyYgNatW8PBwQHPnz/H1q1bceLECQQGBsLCwgIDBgyAv78/rK2tYW5ujuHDh8PLywv169cHALRs2RIeHh7o1asX5s6di9jYWEyaNAm+vr5iD8+QIUOwbNkyjB07Fv3798fx48exfft27N+/X8qnTkRERDIiaUEUHx+P3r174/Hjx7CwsEC1atUQGBiIFi1aAAAWLlwIPT09dOrUCa9fv4aPjw9+/fVX8fv19fWxb98+DB06FF5eXjA1NUWfPn0wY8YM8RxnZ2fs378ffn5+WLx4McqXL481a9bAx8enyJ8vERERyZPs1iGSI65DREREpH20ch0iIiIiIqmwICIiIiLFY0FEREREiif5OkREVDCq6SqpI2gQpnIIIhHpBvYQERERkeKxICIiIiLFY0FEREREiseCiIiIiBSPBREREREpHgsiIiIiUjwWRERERKR4LIiIiIhI8VgQERERkeKxICIiIiLFY0FEREREiseCiIiIiBSPBREREREpHgsiIiIiUjwWRERERKR4LIiIiIhI8VgQERERkeKxICIiIiLFY0FEREREiseCiIiIiBSPBREREREpHgsiIiIiUjwWRERERKR4LIiIiIhI8VgQERERkeKxICIiIiLFY0FEREREiseCiIiIiBSPBREREREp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CyIiIiJSPBZEREREpHgsiIiIiEjxWBARERGR4rEgIiIiIsVjQURERESKx4KIiIiIFI8FERERESkeCyIiIiJSPBZEREREpHgsiIiIiEjxikkdgIiIiIrYVpXUCTR1FyT98ewhIiIiIsVjQURERESKx4KIiIiIFI8FERERESkeCyIiIiJSPBZEREREpHgsiIiIiEjxWBARERGR4rEgIiIiIsVjQURERESKx4KIiIiIFI8FERERESkeN3clIiL6QNNV06WOoGGqMFXqCFqJPURERESkeCyIiIiISPFYEBEREZHiKaogWr58OZycnGBkZIR69eohJCRE6khEREQkA4opiP7880/4+/tj6tSpuHz5MqpXrw4fHx/Ex8dLHY2IiIgkppiCaMGCBRg0aBD69esHDw8PrFy5EiYmJli3bp3U0YiIiEhiiph2n56ejkuXLmHChAlim56eHry9vREcHKxx/uvXr/H69WvxfnJyMgAgJSXl04eVC619rtqZu0Av96tPHqPQtPU9UZDcLzIziyBJ4RQk96tX8vtF0drfkwKc80qGb8wCvd4vPn2OQvsEvyfZr4UgCPmfLCjAw4cPBQDC2bNn1doDAgKEunXrapw/depUAQBvvPHGG2+88aYDt5iYmHxrBUX0EBXWhAkT4O/vL97PysrC06dPUbJkSahUKgmT5S4lJQX29vaIiYmBubm51HEKjLmLFnMXLeYuWsxdtLQhtyAIeP78OcqWLZvvuYooiEqVKgV9fX3ExcWptcfFxcHOzk7jfENDQxgaGqq1WVpafsqIH425ublsfzHzwtxFi7mLFnMXLeYuWnLPbWFhUaDzFDGo2sDAALVq1cKxY8fEtqysLBw7dgxeXl4SJiMiIiI5UEQPEQD4+/ujT58+qF27NurWrYtFixYhLS0N/fr1kzoaERERSUwxBVHXrl2RkJCAKVOmIDY2FjVq1MChQ4dga2srdbSPwtDQEFOnTtW41Cd3zF20mLtoMXfRYu6ipa25c6MShILMRSMiIiLSXYoYQ0RERESUFxZEREREpHgsiIiIiEjxWBARERGR4rEgIiqAU6dOISMjQ6M9IyMDp06dkiAREfF9SR8TCyItpa+vj/j4eI32xMRE6OvrS5BItzVt2hRPnz7VaE9OTkbTpk0lSFQ46enpuH37do4fHtogMzMTV69exbNnz6SOUiAREREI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",
            "text/plain": [
              "<Figure size 640x480 with 1 Axes>"
            ]
          },
          "metadata": {},
          "output_type": "display_data"
        },
        {
          "data": {
            "image/png": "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LF261BhjzEcffWSuvPJKU7duXXPxxRebjIyMCsc4cOCAuffee01ERIQJDAw0cXFxZsGCBWc9jtNjdrkNGzaYPn36mNDQUFO/fn3Tvn17M2vWLGv/2VwfG2PM5MmTjSSza9cuk5ycbOx2uwkJCTFDhgwxx48f/83P0VOY6XEe3nvvPbVq1UpXXXXVWdW///77tXjxYt1222166KGHtHHjRqWlpenrr7/WO++8U+V+jBo1So0aNdLkyZP1/fffa9asWRo5cqT+9a9/STr51/dRo0apQYMG+utf/ypJioyMPOPxjDG66aab9OGHH2ro0KHq2LGjVqxYofHjx+uHH37QzJkz1aRJE73yyit6/PHHdezYMWvqXdu2bc+5/+X3HZ+aoX388cf16KOP6o477tD999+vw4cP6/nnn1ePHj30+eefW3WXLl2qX375RSNGjFB4eLg2bdqk559/XgcOHNDSpUut4yUlJWn79u0aNWqUWrZsqdzcXGVkZCg7O9taJHPKlCmaOnWq4uPjNWLECO3cuVNz587V5s2b9emnn7rMOPj55591ww03qH///rrjjjv05ptvasKECWrfvr369Okj6eRtGaNHj9Ztt92mBx98UIWFhfryyy+1ceNG3X333ZV+Fj169NArr7yiQYMG6frrr9fgwYOtfTk5Obrqqqv0yy+/aPTo0QoPD9fixYt100036c0339Stt97qcqzp06crMDBQDz/8sIqKitw2CyI6Otr67G+//XbVr1+/Ssd57bXXFBwcrH79+qlevXpq3bq1lixZctbfp4ULF6qwsFDDhw9XUFCQwsPDdfXVV2vdunVWnS+//FL5+fny8/PTp59+qsTEREnSxx9/rMsvv1wNGjSQJGVkZOi7777Tvffeq6ioKGt67fbt27VhwwbZbDZdd911at68uZYsWVLhs16yZIlat24th8Mh6ezON/guYjux/UKM7eV2796t2267TUOHDlVycrL++c9/asiQIerUqZPatWtX6Xv++te/Kj8/XwcOHLCm7ZfH17KyMt1000365JNPNHz4cLVt21bbtm3TzJkz9e233+rdd9+1jnP//ffr1Vdf1d13362rrrpKa9asseI2aj5iK7G1NsXWc7mO/fnnn9WvXz8NGDBAt99+u+bOnasBAwZoyZIlGjNmjB544AHdfffd1nov+/fvV8OGDa1xdOvWTTabTSNHjlSTJk30wQcfaOjQoSooKKhwS+HZjiMjI0P9+vVT06ZN9eCDDyoqKkpff/21li1bpgcffNCq83vXx6e64447FBMTo7S0NG3ZskX/+Mc/FBERoaeeeuo3P0uP8HLSpcbKz883kszNN998VvW/+OILI8ncf//9LuUPP/ywkWTWrFljlekcM9bx8fFWJtkYY8aOHWv8/f1NXl6eVdauXbvfzVKXe/fdd40k89hjj7mU33bbbcZms5ndu3dbZWfKQlfm2muvNbGxsebw4cPm8OHD5ptvvjHjx483kkxiYqJV7/vvvzf+/v7m8ccfd3n/tm3bTJ06dVzKT89MG2NMWlqasdlsZt++fcYYY37++eff/GuXMcbk5uaawMBA07t3b1NaWmqVv/DCC0aS+ec//+kyDknm5ZdftsqKiopMVFSUSUpKsspuvvnms/5sTifJpKSkuJSNGTPGSDIff/yxVXb06FETExNjWrZsafW7PJvbqlWrSj+f01Xlr4GDBw82kkyjRo3Mrbfeap5++mnz9ddfn9MY27dvbwYOHGi9/n//7/+Zxo0bm5KSEpd6Z5rpERIS4vKXmfK++vv7m4KCAmPMyb8YREdHmyuvvNJMmDDBGHNy9kdoaKjLjJDKPqfXXnvNSDLr1q2zylJTU01QUJDLdys3N9fUqVPH+s6ezfkG30VsP4nYftKFFtvL/8J9atzLzc01QUFB5qGHHrLKKvurYWJiokusLvfKK68YPz8/l/EZY8y8efNc/jJa/l36v//7P5d6d999NzM9agFi60nE1pNqcmwtd7bXseXjT09Pt8q++eYbI8n4+fmZDRs2WOUrVqwwkszChQutsqFDh5qmTZtWmF0xYMAAY7fbrT7/1jhOj9knTpwwMTExJjo6usKMllO/G2d7fVw+0+O+++5zqXvrrbea8PDwCsfwBp7eUkUFBQWSZGXhfs/7778vSRo3bpxL+UMPPSRJ53UP4/Dhw10ybddcc41KS0u1b9++Kh3v/fffl7+/v0aPHl2hr8YYffDBB1Xu6zfffKMmTZqoSZMmio2N1d/+9jfddNNNLitkv/322yorK9Mdd9yhH3/80dqioqLUpk0bffjhh1bdevXqWf8+fvy4fvzxR1111VUyxujzzz+36gQGBuqjjz7Szz//XGm/Vq1apeLiYo0ZM8bl/r1hw4YpJCSkws+nQYMGLvdYBgYG6sorr9R3331nlYWGhurAgQPavHlz1T6s07z//vu68sor1b17d5d+DB8+XN9//7127NjhUj85Odnl83GnhQsX6oUXXlBMTIzeeecdPfzww2rbtq169eqlH3744Xff/+WXX2rbtm266667rLK77rpLP/74o1asWHFWfUhKSlKTJk1cysrP/fXr10s6OaPjmmuu0TXXXKOPP/5YkvTVV18pLy9P11xzjfW+Uz+nwsJC/fjjj9ZirFu2bLH2DR48WEVFRXrzzTetsn/96186ceKEdT6czfkG30Vsrxpie9X5UmyXpLi4OJf42KRJE11yySUun8G5WLp0qdq2bavY2FiXn3vPnj0lyfq5l3+XTj8/WRi1diC2Vg2xteqqM7ae63VsgwYNNGDAAOv1JZdcotDQULVt21Zdu3a1ysv/Xf65GGP01ltv6cYbb5QxxuXnm5CQoPz8fJfr1LMdx+eff669e/dqzJgxFdZCOfW7cbbXx+UeeOABl9fXXHONfvrpJ+v7700kPaooJCREknT06NGzqr9v3z75+fnpj3/8o0t5VFSUQkNDqxxoJalFixYurxs1aiRJVf4P1759+9SsWbMKv5jKp+CdT19btmypjIwMrVixQnPmzNEf/vAHHT582GVxnV27dskYozZt2liBvnz7+uuvlZuba9XNzs7WkCFDFBYWpgYNGqhJkya69tprJUn5+fmSpKCgID311FP64IMPFBkZqR49emjGjBlyOp0uY5ZOBqFTBQYGqlWrVhXGfNFFF1WY0tWoUSOXz3zChAlq0KCBrrzySrVp00YpKSn69NNPq/zZ7du3r0L/pDP/XGJiYqrcVmVOHa+fn59SUlKUlZWlH3/8Uf/+97/Vp08frVmzxiWon8mrr76q4OBgtWrVSrt379bu3btVt25dtWzZUkuWLDmr/lQ2viuuuEL169e3EhzlSY8ePXros88+U2FhobXv1F+CR44c0YMPPqjIyEjVq1dPTZo0sY5ffh5JUmxsrLp06eLSxyVLlqhbt27Wd/tszjf4LmJ71RDba0dslyqed1LFz+Bc7Nq1S9u3b6/wM7/44oslyfq5l3+XWrdu7fL+yj4b1DzE1qohtvpmbD3X69jKxm+329W8efMKZdL/zsXDhw8rLy9P8+fPr/CzvffeeyXJ5ed7tuPYs2ePJOnSSy/9zXpne31czt3fLXdiTY8qCgkJUbNmzfTVV1+d0/tOP+HPRWlpaaXlZ1q52RhT5baqS3BwsOLj463XV199ta644gr9v//3//Tcc89JOnn/r81m0wcffFDp2MrvEy4tLdX111+vI0eOaMKECYqNjVVwcLB++OEHDRkyxOUxp2PGjNGNN96od999VytWrNCjjz6qtLQ0rVmzRpdffvk5j+NsPvO2bdtq586dWrZsmZYvX6633npLc+bM0aRJkzR16tRzbvNcnW22uvwX56+//lrp/l9++cWl3unCw8N100036aabbtJ1112ntWvXat++fdbaH6czxui1117T8ePHFRcXV2F/bm6ujh07Zv2cz6Sy8QUEBKhr165at26ddu/eLafTqWuuuUaRkZEqKSnRxo0b9fHHHys2NtZllsgdd9yh9evXa/z48erYsaMaNGigsrIy3XDDDRUelzt48GA9+OCDOnDggIqKirRhwwa98MILLnXcfb7Bc4jtVUNsrz2x3d3nXVlZmdq3b69nnnmm0v2nX/SjdiK2Vg2x1fdia1WuY880/t/7XMp/Jvfcc4+Sk5MrrduhQweX1+6cCXgu18eSb3+3SHqch379+mn+/PnKzMy0FjA8k+joaJWVlWnXrl0uixbl5OQoLy/P5T+IjRo1Ul5ensv7i4uLdejQoSr39Vx+aURHR2vVqlU6evSoS9b6m2++sfa7S4cOHXTPPffoxRdf1MMPP6wWLVqodevWMsYoJibG+ktQZbZt26Zvv/1Wixcvdlm4KCMjo9L6rVu31kMPPaSHHnpIu3btUseOHfX3v/9dr776qjWmnTt3qlWrVtZ7iouLtXfvXpdfOOciODhYd955p+68804VFxerf//+evzxx5WamnrOj46Kjo7Wzp07K5Sf78+lSZMmql+/fqXHlk5+JvXr11fjxo1/91idO3fW2rVrdejQoTP2Z+3atTpw4ICmTZtWYQGvn3/+WcOHD9e7777rMg3yXFxzzTV66qmntGrVKjVu3FixsbGy2Wxq166dPv74Y3388cfq16+fS5urV6/W1KlTNWnSJKt8165dlR5/wIABGjdunF577TX9+uuvCggI0J133lmh3m+db/BtxPbzR2w/ezUhtp+NM52LrVu31tatW9WrV6/fPF/Lv0t79uxx+evsmfqPmofYev6IrWevumJrdV/HnqpJkyZq2LChSktLq/yZVqZ8Rt1XX311xuOe6/Wxr+P2lvPwyCOPKDg4WPfff79ycnIq7N+zZ4+effZZSVLfvn0lnVwR+lTlf/k4dXXy1q1buzyBQpLmz59/xoz12QgODq7wC+FM+vbtq9LS0gp/vZ45c6ZsNpu1yrK7PPLIIyopKbE+i/79+8vf319Tp06tkBk0xuinn36S9L9s4ql1jDHWZ17ul19+UWFhoUtZ69at1bBhQxUVFUmS4uPjFRgYqOeee87leAsWLFB+fn6VVo8v72e5wMBAxcXFyRijkpKScz5e3759tWnTJmVmZlplx48f1/z589WyZctKs81nw9/fX71799Z7772n7Oxsl33Z2dl677331Lt3b+vzdjqdFe6DlE7+olu9enWl01FPVT4lcPz48brttttctmHDhqlNmzZnfYtLZa655hoVFRVp1qxZ6t69u3Xhcs011+iVV17RwYMHXe5Xr+w8kip+V8s1btxYffr00auvvqolS5bohhtucPlPw9mcb/BtxHb3ILafHV+J7ecrODi40unOd9xxh3744Qe99NJLFfb9+uuvOn78uCRZ51/5X6/LnSkWo+YhtroHsfXsVFdsre7r2FP5+/srKSlJb731VqWzpA4fPlyl415xxRWKiYnRrFmzKpzn5T/Pc70+9nXM9DgPrVu3Vnp6uu688061bdtWgwcP1qWXXqri4mKtX79eS5cu1ZAhQyRJl112mZKTkzV//nzl5eXp2muv1aZNm7R48WLdcsst+tOf/mQd9/7779cDDzygpKQkXX/99dq6datWrFhxXn+N6dSpk+bOnavHHntMf/zjHxUREWEtIna6G2+8UX/605/017/+Vd9//70uu+wyrVy5Uv/+9781ZsyYCvfbnq+4uDj17dtX//jHP/Too4+qdevWeuyxx5Samqrvv/9et9xyixo2bKi9e/fqnXfe0fDhw/Xwww8rNjZWrVu31sMPP6wffvhBISEheuuttyrcN/btt9+qV69euuOOOxQXF6c6deronXfeUU5OjrX+RJMmTZSamqqpU6fqhhtu0E033aSdO3dqzpw56tKlS5Wytb1791ZUVJSuvvpqRUZG6uuvv9YLL7ygxMTEs17I61R/+ctf9Nprr6lPnz4aPXq0wsLCtHjxYu3du1dvvfWWy0JS5+qJJ55Qt27ddMUVV2j48OFq2bKlvv/+e82fP182m01PPPGEVffAgQO68sor1bNnT/Xq1UtRUVHKzc3Va6+9pq1bt2rMmDFnPFeLior01ltv6frrrz9jxv6mm27Ss88+q9zcXEVERJzzWBwOh+rUqaOdO3dq+PDhVnmPHj00d+5cSXJJeoSEhFj3q5aUlOgPf/iDVq5cqb17956xjcGDB+u2226TdPLRYKc6m/MNvo3Y7h7E9rPjK7H9fHXq1En/+te/NG7cOHXp0kUNGjTQjTfeqEGDBumNN97QAw88oA8//FBXX321SktL9c033+iNN97QihUr1LlzZ3Xs2FF33XWX5syZo/z8fF111VVavXq1du/e7bY+wruIre5BbD071RFbPXEde7onn3xSH374obp27aphw4YpLi5OR44c0ZYtW7Rq1SodOXLknI/p5+enuXPn6sYbb1THjh117733qmnTpvrmm2+0fft2rVixokrXxz6tOh4Jc6H59ttvzbBhw0zLli1NYGCgadiwobn66qvN888/bwoLC616JSUlZurUqSYmJsYEBASY5s2bm9TUVJc6xpx8pOaECRNM48aNTf369U1CQoLZvXv3GR+9tXnzZpf3V/YoOafTaRITE03Dhg2NpN99DNfRo0fN2LFjTbNmzUxAQIBp06aN+dvf/ubyGCNjzv3RW2eq+9FHH1V45Nhbb71lunfvboKDg01wcLCJjY01KSkpZufOnVadHTt2mPj4eNOgQQPTuHFjM2zYMLN161aXxz39+OOPJiUlxcTGxprg4GBjt9tN165dzRtvvFGhHy+88IKJjY01AQEBJjIy0owYMaLCo5zONI7TH6364osvmh49epjw8HATFBRkWrdubcaPH2/y8/N/97NSJY/eMsaYPXv2mNtuu82EhoaaunXrmiuvvNIsW7bMpU75z3/p0qW/286pvv76a3PnnXeaiIgIU6dOHRMREWEGDBhQ4VG0BQUF5tlnnzUJCQnmoosuMgEBAaZhw4bG4XCYl156qcI5cqq33nrLSDILFiw4Y53yc+HZZ581xpz5kbW/9Si1Ll26GElm48aNVtmBAweMJNO8efMK9Q8cOGBuvfVWExoaaux2u7n99tvNwYMHz/gYvKKiItOoUSNjt9vNr7/+6rLvXM43+DZiO7HdmAsnthtz8hGfpz4Ks9y1117rcm5Vdi4eO3bM3H333SY0NNRIcvnMiouLzVNPPWXatWtngoKCTKNGjUynTp3M1KlTXT63X3/91YwePdqEh4eb4OBgc+ONN5r9+/fzyNpahthKbDWmZsbWqlzHnmn8Z4q3lY0lJyfHpKSkmObNm5uAgAATFRVlevXqZebPn39W46jsHDfGmE8++cRcf/31pmHDhiY4ONh06NDBPP/889b+s70+Ln9k7eHDh12OX/6dO/XR6N5iM8YHVhYBgBrkxIkTatasmW688UYtWLDA290BAAAAcAas6QEA5+jdd9/V4cOHXRYCAwAAAOB7mOkBAGdp48aN+vLLLzV9+nQ1btxYW7Zs8XaXAAAAAPwGZnoAwFmaO3euRowYoYiICL388sve7g4AAACA38FMDwAAAAAAUCsx0wMAAAAAANRKdbzdAV9QVlamgwcPqmHDhrLZbN7uDgBYjDE6evSomjVrVqVnytckxGIAvox4DADeV6VY7LWH5fqQ8mfAs7Gxsfnqtn//fm+HympHLGZjY6sJW3XG4xMnTpiJEyeali1bmrp165pWrVqZadOmmbKyMqtOWVmZefTRR01UVJSpW7eu6dWrl/n2229djvPTTz+Zu+++2zRs2NDY7XZz3333maNHj551P4jHbGxsvr6dSyxmpoekhg0bSpL279+vkJAQL/cGAP6noKBAzZs3t+JUbUYsBuDLPBGPn3rqKc2dO1eLFy9Wu3bt9Nlnn+nee++V3W7X6NGjJUkzZszQc889p8WLFysmJkaPPvqoEhIStGPHDtWtW1eSNHDgQB06dEgZGRkqKSnRvffeq+HDhys9Pf2s+kE8BuCrqhKLWchUJz84u92u/Px8AjsAn3IhxacLaawAah5PxKh+/fopMjJSCxYssMqSkpJUr149vfrqqzLGqFmzZnrooYf08MMPS5Ly8/MVGRmpRYsWacCAAfr6668VFxenzZs3q3PnzpKk5cuXq2/fvjpw4ICaNWtWod2ioiIVFRW5jLV58+bEYwA+pyqxuHbfkAgAAADUEFdddZVWr16tb7/9VpK0detWffLJJ+rTp48kae/evXI6nYqPj7feY7fb1bVrV2VmZkqSMjMzFRoaaiU8JCk+Pl5+fn7auHFjpe2mpaXJbrdbW/PmzatriADgcSQ9AOAC17JlS9lstgpbSkqKJKmwsFApKSkKDw9XgwYNlJSUpJycHJdjZGdnKzExUfXr11dERITGjx+vEydOeGM4AFBj/eUvf9GAAQMUGxurgIAAXX755RozZowGDhwoSXI6nZKkyMhIl/dFRkZa+5xOpyIiIlz216lTR2FhYVad06Wmpio/P9/a9u/f7+6hAYDXsKYHAFzgNm/erNLSUuv1V199peuvv1633367JGns2LH673//q6VLl8put2vkyJHq37+/Pv30U0lSaWmpEhMTFRUVpfXr1+vQoUMaPHiwAgIC9MQTT3hlTABQE73xxhtasmSJ0tPT1a5dO33xxRcaM2aMmjVrpuTk5GprNygoSEFBQdV2fADwJpIeAHCBa9KkicvrJ598Uq1bt9a1116r/Px8LViwQOnp6erZs6ckaeHChWrbtq02bNigbt26aeXKldqxY4dWrVqlyMhIdezYUdOnT9eECRM0ZcoUBQYGemNYAFDjjB8/3prtIUnt27fXvn37lJaWpuTkZEVFRUmScnJy1LRpU+t9OTk56tixoyQpKipKubm5Lsc9ceKEjhw5Yr0fAC4k3N4CALAUFxfr1Vdf1X333SebzaasrCyVlJS43D8eGxurFi1auNw/3r59e5fp1gkJCSooKND27dvP2FZRUZEKCgpcNgC4kP3yyy/y83O9PPf391dZWZkkKSYmRlFRUVq9erW1v6CgQBs3bpTD4ZAkORwO5eXlKSsry6qzZs0alZWVqWvXrh4YBQD4FmZ6AAAs7777rvLy8jRkyBBJJ+8NDwwMVGhoqEu90+8fr+z+8vJ9Z5KWlqapU6e6r/MAUMPdeOONevzxx9WiRQu1a9dOn3/+uZ555hndd999kiSbzaYxY8boscceU5s2baxH1jZr1ky33HKLJKlt27a64YYbNGzYMM2bN08lJSUaOXKkBgwYUOmTWwCgtiPpAQCwLFiwQH369PHIhXFqaqrGjRtnvS5/RCIAXKief/55Pfroo/q///s/5ebmqlmzZvrzn/+sSZMmWXUeeeQRHT9+XMOHD1deXp66d++u5cuXq27duladJUuWaOTIkerVq5f8/PyUlJSk5557zhtDAgCvI+kBAJAk7du3T6tWrdLbb79tlUVFRam4uFh5eXkusz1ycnKse8OjoqK0adMml2OVP93lt+4fZ+E8AHDVsGFDzZo1S7NmzTpjHZvNpmnTpmnatGlnrBMWFqb09PRq6CEA1Dys6QEAkHRygdKIiAglJiZaZZ06dVJAQIDL/eM7d+5Udna2y/3j27Ztc1k4LyMjQyEhIYqLi/PcAAAAAIDTMNMDAKCysjItXLhQycnJqlPnf78a7Ha7hg4dqnHjxiksLEwhISEaNWqUHA6HunXrJknq3bu34uLiNGjQIM2YMUNOp1MTJ05USkoKMzkAAADgVSQ9AABatWqVsrOzrcXyTjVz5kzrnvCioiIlJCRozpw51n5/f38tW7ZMI0aMkMPhUHBwsJKTk39z6jUAAADgCTZjjPF2J7ytoKBAdrtd+fn5CgkJ8XZ3AMByIcWnC2msAGqeCylGXUhjBVCzVCU+saYHAAAAAAColUh6AAAAAACAWok1PeATbFNt1XJcM/mCv3sLAM4asRgAfAPxGHAfr870KC0t1aOPPqqYmBjVq1dPrVu31vTp03XqMiPGGE2aNElNmzZVvXr1FB8fr127drkc58iRIxo4cKBCQkIUGhqqoUOH6tixY54eDgAAAAAA8CFeTXo89dRTmjt3rl544QV9/fXXeuqppzRjxgw9//zzVp0ZM2boueee07x587Rx40YFBwcrISFBhYWFVp2BAwdq+/btysjI0LJly7Ru3ToNHz7cG0MCAAAAAAA+wqu3t6xfv14333yzEhMTJUktW7bUa6+9pk2bNkk6Octj1qxZmjhxom6++WZJ0ssvv6zIyEi9++67GjBggL7++mstX75cmzdvVufOnSVJzz//vPr27aunn35azZo1q9BuUVGRioqKrNcFBQXVPVQAAAAAAOBhXp3pcdVVV2n16tX69ttvJUlbt27VJ598oj59+kiS9u7dK6fTqfj4eOs9drtdXbt2VWZmpiQpMzNToaGhVsJDkuLj4+Xn56eNGzdW2m5aWprsdru1NW/evLqGCAAAAAAAvMSrMz3+8pe/qKCgQLGxsfL391dpaakef/xxDRw4UJLkdDolSZGRkS7vi4yMtPY5nU5FRES47K9Tp47CwsKsOqdLTU3VuHHjrNcFBQUkPgAAAAAAqGW8mvR44403tGTJEqWnp6tdu3b64osvNGbMGDVr1kzJycnV1m5QUJCCgoKq7fgAAAAAAMD7vJr0GD9+vP7yl79owIABkqT27dtr3759SktLU3JysqKioiRJOTk5atq0qfW+nJwcdezYUZIUFRWl3Nxcl+OeOHFCR44csd4PAAAAAAAuPF5d0+OXX36Rn59rF/z9/VVWViZJiomJUVRUlFavXm3tLygo0MaNG+VwOCRJDodDeXl5ysrKsuqsWbNGZWVl6tq1qwdGAQAAAAAAfJFXZ3rceOONevzxx9WiRQu1a9dOn3/+uZ555hndd999kiSbzaYxY8boscceU5s2bRQTE6NHH31UzZo10y233CJJatu2rW644QYNGzZM8+bNU0lJiUaOHKkBAwZU+uQWAAAAAABwYfBq0uP555/Xo48+qv/7v/9Tbm6umjVrpj//+c+aNGmSVeeRRx7R8ePHNXz4cOXl5al79+5avny56tata9VZsmSJRo4cqV69esnPz09JSUl67rnnvDEkAAAAAADgI7ya9GjYsKFmzZqlWbNmnbGOzWbTtGnTNG3atDPWCQsLU3p6ejX0EAAAAAAA1FReXdMDAAAAAACgupD0AAAAAAAAtRJJDwAAAAAAUCuR9AAAAAAAALUSSQ8AAAAAAFArkfQAAAAAAAC1EkkPAAAAAABQK5H0AAAAAAAAtRJJDwAAAAAAUCuR9AAAAAAAALUSSQ8AAAAAAFArkfQAAAAAAAC1EkkPAAAAAABQK5H0AAAAAHxAy5YtZbPZKmwpKSmSpMLCQqWkpCg8PFwNGjRQUlKScnJyXI6RnZ2txMRE1a9fXxERERo/frxOnDjhjeEAgE8g6QEAAAD4gM2bN+vQoUPWlpGRIUm6/fbbJUljx47Ve++9p6VLl2rt2rU6ePCg+vfvb72/tLRUiYmJKi4u1vr167V48WItWrRIkyZN8sp4AMAXkPQAAAAAfECTJk0UFRVlbcuWLVPr1q117bXXKj8/XwsWLNAzzzyjnj17qlOnTlq4cKHWr1+vDRs2SJJWrlypHTt26NVXX1XHjh3Vp08fTZ8+XbNnz1ZxcbGXRwcA3kHSAwAAAPAxxcXFevXVV3XffffJZrMpKytLJSUlio+Pt+rExsaqRYsWyszMlCRlZmaqffv2ioyMtOokJCSooKBA27dvP2NbRUVFKigocNkAoLYg6QEAAAD4mHfffVd5eXkaMmSIJMnpdCowMFChoaEu9SIjI+V0Oq06pyY8yveX7zuTtLQ02e12a2vevLn7BgIAXkbSAwAAAPAxCxYsUJ8+fdSsWbNqbys1NVX5+fnWtn///mpvEwA8pY63OwAAAADgf/bt26dVq1bp7bfftsqioqJUXFysvLw8l9keOTk5ioqKsups2rTJ5VjlT3cpr1OZoKAgBQUFuXEEAOA7mOkBAAAA+JCFCxcqIiJCiYmJVlmnTp0UEBCg1atXW2U7d+5Udna2HA6HJMnhcGjbtm3Kzc216mRkZCgkJERxcXGeGwAA+BBmegAAAAA+oqysTAsXLlRycrLq1PnfpbrdbtfQoUM1btw4hYWFKSQkRKNGjZLD4VC3bt0kSb1791ZcXJwGDRqkGTNmyOl0auLEiUpJSWEmB4ALFkkPAAAAwEesWrVK2dnZuu+++yrsmzlzpvz8/JSUlKSioiIlJCRozpw51n5/f38tW7ZMI0aMkMPhUHBwsJKTkzVt2jRPDgEAfAq3twAA9MMPP+iee+5ReHi46tWrp/bt2+uzzz6z9htjNGnSJDVt2lT16tVTfHy8du3a5XKMI0eOaODAgQoJCVFoaKiGDh2qY8eOeXooAFCj9e7dW8YYXXzxxRX21a1bV7Nnz9aRI0d0/Phxvf322xXW6oiOjtb777+vX375RYcPH9bTTz/tMmMEAC40JD0A4AL3888/6+qrr1ZAQIA++OAD7dixQ3//+9/VqFEjq86MGTP03HPPad68edq4caOCg4OVkJCgwsJCq87AgQO1fft2ZWRkaNmyZVq3bp2GDx/ujSEBAAAAkri9BQAueE899ZSaN2+uhQsXWmUxMTHWv40xmjVrliZOnKibb75ZkvTyyy8rMjJS7777rgYMGKCvv/5ay5cv1+bNm9W5c2dJ0vPPP6++ffvq6aef9sgjFwEAAIDTMdMDAC5w//nPf9S5c2fdfvvtioiI0OWXX66XXnrJ2r937145nU7Fx8dbZXa7XV27dlVmZqYkKTMzU6GhoVbCQ5Li4+Pl5+enjRs3VtpuUVGRCgoKXDYAAADAnUh6AMAF7rvvvtPcuXPVpk0brVixQiNGjNDo0aO1ePFiSZLT6ZQkRUZGurwvMjLS2ud0OhUREeGyv06dOgoLC7PqnC4tLU12u93amjdv7u6hAQAA4AJH0gMALnBlZWW64oor9MQTT+jyyy/X8OHDNWzYMM2bN69a201NTVV+fr617d+/v1rbAwAAwIXHq0mPli1bymazVdhSUlIkSYWFhUpJSVF4eLgaNGigpKQk5eTkuBwjOztbiYmJql+/viIiIjR+/HidOHHCG8MBgBqpadOmiouLcylr27atsrOzJcl6MsDp8TcnJ8faFxUVpdzcXJf9J06c0JEjRyo8WaBcUFCQQkJCXDYAAADAnbya9Ni8ebMOHTpkbRkZGZKk22+/XZI0duxYvffee1q6dKnWrl2rgwcPqn///tb7S0tLlZiYqOLiYq1fv16LFy/WokWLNGnSJK+MBwBqoquvvlo7d+50Kfv2228VHR0t6eSiplFRUVq9erW1v6CgQBs3bpTD4ZAkORwO5eXlKSsry6qzZs0alZWVqWvXrh4YBQAAAFCRV5/e0qRJE5fXTz75pFq3bq1rr71W+fn5WrBggdLT09WzZ09J0sKFC9W2bVtt2LBB3bp108qVK7Vjxw6tWrVKkZGR6tixo6ZPn64JEyZoypQpCgwM9MawAKBGGTt2rK666io98cQTuuOOO7Rp0ybNnz9f8+fPlyTZbDaNGTNGjz32mNq0aaOYmBg9+uijatasmW655RZJJ2eG3HDDDdZtMSUlJRo5cqQGDBjAk1sAAADgNT6zpkdxcbFeffVV3XfffbLZbMrKylJJSYnL0wJiY2PVokULl6cFtG/f3mVxvYSEBBUUFGj79u1nbIsnBgDA/3Tp0kXvvPOOXnvtNV166aWaPn26Zs2apYEDB1p1HnnkEY0aNUrDhw9Xly5ddOzYMS1fvlx169a16ixZskSxsbHq1auX+vbtq+7du1uJEwAAAMAbvDrT41Tvvvuu8vLyNGTIEEknnwQQGBio0NBQl3qnPy2gsqcJlO87k7S0NE2dOtV9nQeAGq5fv37q16/fGffbbDZNmzZN06ZNO2OdsLAwpaenV0f3AAAAgCrxmZkeCxYsUJ8+fTwyDZonBgAAAAAAUPv5xEyPffv2adWqVXr77betsqioKBUXFysvL89ltsfpTwvYtGmTy7HKny5wpqcFSCefGBAUFOTGEQAAAAAAAF/jEzM9Fi5cqIiICCUmJlplnTp1UkBAgMvTAnbu3Kns7GyXpwVs27bN5TGJGRkZCgkJqfD4RQAAAAAAcGHx+kyPsrIyLVy4UMnJyapT53/dsdvtGjp0qMaNG6ewsDCFhIRo1KhRcjgc6tatmySpd+/eiouL06BBgzRjxgw5nU5NnDhRKSkpzOQAAAAAAOAC5/Wkx6pVq5Sdna377ruvwr6ZM2fKz89PSUlJKioqUkJCgubMmWPt9/f317JlyzRixAg5HA4FBwcrOTn5NxfaAwAAAAAAFwavJz169+4tY0yl++rWravZs2dr9uzZZ3x/dHS03n///erqHgAAAAAAqKF8Yk0PAAAAAAAAdyPpAQAAAAAAaiWSHgAAAAAAoFYi6QEAAAAAAGolkh4AAAAAAKBWIukBAAAAAABqJZIeAAAAAACgViLpAQAAAAAAaiWSHgAAAAAAoFYi6QEAAAAAAGolkh4AAAAAAKBWIukBAAAAAABqJZIeAAAAAACgViLpAQAAAAAAaiWSHgAAAAAAoFYi6QEAAAAAAGolkh4AAACAj/jhhx90zz33KDw8XPXq1VP79u312WefWfuNMZo0aZKaNm2qevXqKT4+Xrt27XI5xpEjRzRw4ECFhIQoNDRUQ4cO1bFjxzw9FADwCSQ9AAAAAB/w888/6+qrr1ZAQIA++OAD7dixQ3//+9/VqFEjq86MGTP03HPPad68edq4caOCg4OVkJCgwsJCq87AgQO1fft2ZWRkaNmyZVq3bp2GDx/ujSEBgNfV8XYHAAAAAEhPPfWUmjdvroULF1plMTEx1r+NMZo1a5YmTpyom2++WZL08ssvKzIyUu+++64GDBigr7/+WsuXL9fmzZvVuXNnSdLzzz+vvn376umnn1azZs08OygA8DJmegAAAAA+4D//+Y86d+6s22+/XREREbr88sv10ksvWfv37t0rp9Op+Ph4q8xut6tr167KzMyUJGVmZio0NNRKeEhSfHy8/Pz8tHHjxkrbLSoqUkFBgcsGALUFSQ8AAADAB3z33XeaO3eu2rRpoxUrVmjEiBEaPXq0Fi9eLElyOp2SpMjISJf3RUZGWvucTqciIiJc9tepU0dhYWFWndOlpaXJbrdbW/Pmzd09NADwGpIeAAAAgA8oKyvTFVdcoSeeeEKXX365hg8frmHDhmnevHnV2m5qaqry8/Otbf/+/dXaHgB4EkkPAAAAwAc0bdpUcXFxLmVt27ZVdna2JCkqKkqSlJOT41InJyfH2hcVFaXc3FyX/SdOnNCRI0esOqcLCgpSSEiIywYAtQVJDwAAfJjNVj0bAN9z9dVXa+fOnS5l3377raKjoyWdXNQ0KipKq1evtvYXFBRo48aNcjgckiSHw6G8vDxlZWVZddasWaOysjJ17drVA6MAAN/C01sAAAAAHzB27FhdddVVeuKJJ3THHXdo06ZNmj9/vubPny9JstlsGjNmjB577DG1adNGMTExevTRR9WsWTPdcsstkk7ODLnhhhus22JKSko0cuRIDRgwgCe3ALggkfQAAAAAfECXLl30zjvvKDU1VdOmTVNMTIxmzZqlgQMHWnUeeeQRHT9+XMOHD1deXp66d++u5cuXq27duladJUuWaOTIkerVq5f8/PyUlJSk5557zhtDAgCvI+kBAAAA+Ih+/fqpX79+Z9xvs9k0bdo0TZs27Yx1wsLClJ6eXh3dA4AahzU9AAAAAABArUTSAwAAAAAA1EokPQAAAAAAQK3k9aTHDz/8oHvuuUfh4eGqV6+e2rdvr88++8zab4zRpEmT1LRpU9WrV0/x8fHatWuXyzGOHDmigQMHKiQkRKGhoRo6dKiOHTvm6aEAAAAAAAAf4tWkx88//6yrr75aAQEB+uCDD7Rjxw79/e9/V6NGjaw6M2bM0HPPPad58+Zp48aNCg4OVkJCggoLC606AwcO1Pbt25WRkaFly5Zp3bp1Gj58uDeGBAAAAAAAfIRXkx5PPfWUmjdvroULF+rKK69UTEyMevfurdatW0s6Octj1qxZmjhxom6++WZ16NBBL7/8sg4ePKh3331XkvT1119r+fLl+sc//qGuXbuqe/fuev755/X666/r4MGDlbZbVFSkgoIClw0ALlRTpkyRzWZz2WJjY639hYWFSklJUXh4uBo0aKCkpCTl5OS4HCM7O1uJiYmqX7++IiIiNH78eJ04ccLTQwEAAABceDXp8Z///EedO3fW7bffroiICF1++eV66aWXrP179+6V0+lUfHy8VWa329W1a1dlZmZKkjIzMxUaGqrOnTtbdeLj4+Xn56eNGzdW2m5aWprsdru1NW/evJpGCAA1Q7t27XTo0CFr++STT6x9Y8eO1XvvvaelS5dq7dq1OnjwoPr372/tLy0tVWJiooqLi7V+/XotXrxYixYt0qRJk7wxFAAAAMDi1aTHd999p7lz56pNmzZasWKFRowYodGjR2vx4sWSJKfTKUmKjIx0eV9kZKS1z+l0KiIiwmV/nTp1FBYWZtU5XWpqqvLz861t//797h4aANQoderUUVRUlLU1btxYkpSfn68FCxbomWeeUc+ePdWpUyctXLhQ69ev14YNGyRJK1eu1I4dO/Tqq6+qY8eO6tOnj6ZPn67Zs2eruLj4jG0y6w4AAADVzatJj7KyMl1xxRV64okndPnll2v48OEaNmyY5s2bV63tBgUFKSQkxGUDgAvZrl271KxZM7Vq1UoDBw5Udna2JCkrK0slJSUuM+5iY2PVokULlxl37du3d0lQJyQkqKCgQNu3bz9jm8y6AwAAQHXzatKjadOmiouLcylr27atdbEdFRUlSRXuHc/JybH2RUVFKTc312X/iRMndOTIEasOAODMunbtqkWLFmn58uWaO3eu9u7dq2uuuUZHjx6V0+lUYGCgQkNDXd5z+oy7ymbkle87E2bdAQAAoLrV8WbjV199tXbu3OlS9u233yo6OlqSFBMTo6ioKK1evVodO3aUJBUUFGjjxo0aMWKEJMnhcCgvL09ZWVnq1KmTJGnNmjUqKytT165dPTcYAKih+vTpY/27Q4cO6tq1q6Kjo/XGG2+oXr161dZuUFCQgoKCqu34AAAAgFdneowdO1YbNmzQE088od27dys9PV3z589XSkqKJMlms2nMmDF67LHH9J///Efbtm3T4MGD1axZM91yyy2STs4MueGGGzRs2DBt2rRJn376qUaOHKkBAwaoWbNmXhwdANRMoaGhuvjii7V7925FRUWpuLhYeXl5LnVOn3FX2Yy88n0AAACAt3g16dGlSxe98847eu2113TppZdq+vTpmjVrlgYOHGjVeeSRRzRq1CgNHz5cXbp00bFjx7R8+XLVrVvXqrNkyRLFxsaqV69e6tu3r7p376758+d7Y0gAUOMdO3ZMe/bsUdOmTdWpUycFBARo9erV1v6dO3cqOztbDodD0skZd9u2bXO51TAjI0MhISEVbmEEAAAAPMmrt7dIUr9+/dSvX78z7rfZbJo2bZqmTZt2xjphYWFKT0+vju4BQK338MMP68Ybb1R0dLQOHjyoyZMny9/fX3fddZfsdruGDh2qcePGKSwsTCEhIRo1apQcDoe6desmSerdu7fi4uI0aNAgzZgxQ06nUxMnTlRKSgq3rwAAAMCrvJ70AAB414EDB3TXXXfpp59+UpMmTdS9e3dt2LBBTZo0kSTNnDlTfn5+SkpKUlFRkRISEjRnzhzr/f7+/lq2bJlGjBghh8Oh4OBgJScn/2ayGgAAAPAEkh4AcIF7/fXXf3N/3bp1NXv2bM2ePfuMdaKjo/X++++7u2sAAADAefHqmh4AAAAAAADVhaQHAAAAAAColUh6AAAAAACAWomkBwAAAAAAqJVIegAAAAAAgFqJpAcAAAAAAKiVSHoAAAAAAIBaiaQHAAAAAAColUh6AAAAAACAWomkBwAAAAAAqJVIegAAAAAAgFqJpAcAAAAAAKiVSHoAAAAAAIBaiaQHAAAAAAColUh6AAAAAACAWomkBwAAAAAAqJVIegAAAAA+YMqUKbLZbC5bbGystb+wsFApKSkKDw9XgwYNlJSUpJycHJdjZGdnKzExUfXr11dERITGjx+vEydOeHooAOAz6ni7AwAAAABOateunVatWmW9rlPnf5frY8eO1X//+18tXbpUdrtdI0eOVP/+/fXpp59KkkpLS5WYmKioqCitX79ehw4d0uDBgxUQEKAnnnjC42MBAF9A0gMAAADwEXXq1FFUVFSF8vz8fC1YsEDp6enq2bOnJGnhwoVq27atNmzYoG7dumnlypXasWOHVq1apcjISHXs2FHTp0/XhAkTNGXKFAUGBnp6OADgddzeAgAAAPiIXbt2qVmzZmrVqpUGDhyo7OxsSVJWVpZKSkoUHx9v1Y2NjVWLFi2UmZkpScrMzFT79u0VGRlp1UlISFBBQYG2b99+xjaLiopUUFDgsgFAbUHSAwAAAPABXbt21aJFi7R8+XLNnTtXe/fu1TXXXKOjR4/K6XQqMDBQoaGhLu+JjIyU0+mUJDmdTpeER/n+8n1nkpaWJrvdbm3Nmzd378AAwIu4vQUAAADwAX369LH+3aFDB3Xt2lXR0dF64403VK9evWprNzU1VePGjbNeFxQUkPgAUGsw0wMAAADwQaGhobr44ou1e/duRUVFqbi4WHl5eS51cnJyrDVAoqKiKjzNpfx1ZeuElAsKClJISIjLBgC1BUkPAAAAwAcdO3ZMe/bsUdOmTdWpUycFBARo9erV1v6dO3cqOztbDodDkuRwOLRt2zbl5uZadTIyMhQSEqK4uDiP9x8AfAG3twAAAAA+4OGHH9aNN96o6OhoHTx4UJMnT5a/v7/uuusu2e12DR06VOPGjVNYWJhCQkI0atQoORwOdevWTZLUu3dvxcXFadCgQZoxY4acTqcmTpyolJQUBQUFeXl0AOAdJD0AAAAAH3DgwAHddddd+umnn9SkSRN1795dGzZsUJMmTSRJM2fOlJ+fn5KSklRUVKSEhATNmTPHer+/v7+WLVumESNGyOFwKDg4WMnJyZo2bZq3hgQAXkfSAwAAAPABr7/++m/ur1u3rmbPnq3Zs2efsU50dLTef/99d3cNAGosr67pMWXKFNlsNpctNjbW2l9YWKiUlBSFh4erQYMGSkpKqrA4U3Z2thITE1W/fn1FRERo/PjxOnHihKeHAgAAAAAAfIzXZ3q0a9dOq1atsl7XqfO/Lo0dO1b//e9/tXTpUtntdo0cOVL9+/fXp59+KkkqLS1VYmKioqKitH79eh06dEiDBw9WQECAnnjiCY+PBQAAAAAA+A6vJz3q1KlT6SO08vPztWDBAqWnp6tnz56SpIULF6pt27basGGDunXrppUrV2rHjh1atWqVIiMj1bFjR02fPl0TJkzQlClTFBgY6OnhAAAAAAAAH+H1R9bu2rVLzZo1U6tWrTRw4EBlZ2dLkrKyslRSUqL4+HirbmxsrFq0aKHMzExJUmZmptq3b6/IyEirTkJCggoKCrR9+/YztllUVKSCggKXDQAAAAAA1C5eTXp07dpVixYt0vLlyzV37lzt3btX11xzjY4ePSqn06nAwECFhoa6vCcyMlJOp1OS5HQ6XRIe5fvL951JWlqa7Ha7tTVv3ty9AwMAAAAAAF7n1dtb+vTpY/27Q4cO6tq1q6Kjo/XGG2+oXr161dZuamqqxo0bZ70uKCgg8QEAAAAAQC3j9dtbThUaGqqLL75Yu3fvVlRUlIqLi5WXl+dSJycnx1oDJCoqqsLTXMpfV7ZOSLmgoCCFhIS4bAAAAAAAoHbxqaTHsWPHtGfPHjVt2lSdOnVSQECAVq9ebe3fuXOnsrOz5XA4JEkOh0Pbtm1Tbm6uVScjI0MhISGKi4vzeP8BAAAAAIDv8OrtLQ8//LBuvPFGRUdH6+DBg5o8ebL8/f111113yW63a+jQoRo3bpzCwsIUEhKiUaNGyeFwqFu3bpKk3r17Ky4uToMGDdKMGTPkdDo1ceJEpaSkKCgoyJtDAwAAAAAAXubVpMeBAwd011136aefflKTJk3UvXt3bdiwQU2aNJEkzZw5U35+fkpKSlJRUZESEhI0Z84c6/3+/v5atmyZRowYIYfDoeDgYCUnJ2vatGneGhIAAAAAAPARXr295fXXX9fBgwdVVFSkAwcO6PXXX1fr1q2t/XXr1tXs2bN15MgRHT9+XG+//XaFtTqio6P1/vvv65dfftHhw4f19NNPq04dr+ZyAKBGe/LJJ2Wz2TRmzBirrLCwUCkpKQoPD1eDBg2UlJRUYU2l7OxsJSYmqn79+oqIiND48eN14sQJD/ceAAAA+B+fWtMDAOBdmzdv1osvvqgOHTq4lI8dO1bvvfeeli5dqrVr1+rgwYPq37+/tb+0tFSJiYkqLi7W+vXrtXjxYi1atEiTJk3y9BAAAAAAC0kPAICkk4tJDxw4UC+99JIaNWpklefn52vBggV65pln1LNnT3Xq1EkLFy7U+vXrtWHDBknSypUrtWPHDr366qvq2LGj+vTpo+nTp2v27NkqLi721pAAAABwgSPpAQCQJKWkpCgxMVHx8fEu5VlZWSopKXEpj42NVYsWLZSZmSlJyszMVPv27RUZGWnVSUhIUEFBgbZv315pe0VFRSooKHDZAAAAAHdi8QsAgF5//XVt2bJFmzdvrrDP6XQqMDBQoaGhLuWRkZFyOp1WnVMTHuX7y/dVJi0tTVOnTnVD7wEAAIDKMdMDAC5w+/fv14MPPqglS5aobt26Hms3NTVV+fn51rZ//36PtQ0AAIALA0kPALjAZWVlKTc3V1dccYXq1KmjOnXqaO3atXruuedUp04dRUZGqri4WHl5eS7vy8nJsZ6oFRUVVeFpLuWvT3/qVrmgoCCFhIS4bAAAAIA7VSnp0apVK/30008VyvPy8tSqVavz7hQA4Pe5Kxb36tVL27Zt0xdffGFtnTt31sCBA61/BwQEaPXq1dZ7du7cqezsbDkcDkmSw+HQtm3blJuba9XJyMhQSEiI4uLizmOUAOD7uDYGAN9VpTU9vv/+e5WWllYoLyoq0g8//HDenQIA/D53xeKGDRvq0ksvdSkLDg5WeHi4VT506FCNGzdOYWFhCgkJ0ahRo+RwONStWzdJUu/evRUXF6dBgwZpxowZcjqdmjhxolJSUhQUFHQeowQA38e1MQD4rnNKevznP/+x/r1ixQrZ7XbrdWlpqVavXq2WLVu6rXMAgIq8EYtnzpwpPz8/JSUlqaioSAkJCZozZ46139/fX8uWLdOIESPkcDgUHBys5ORkTZs2za39AABfwrUxAPg+mzHGnG1lP7+Td8PYbDad/raAgAC1bNlSf//739WvXz/39rKaFRQUyG63Kz8/n3vKvcQ21VYtxzWTz/r0BnxSZfGJWHxhsVVPeFRlv/2JxcCZEY/hScRjoHJViU/nNNOjrKxMkhQTE6PNmzercePG595LAMB5IRYDgG8gHgOA76vSmh579+51dz8AAOeIWAwAvoF4DAC+q0pJD0lavXq1Vq9erdzcXCvLXe6f//zneXcM3uXJ6dQAqo5YDAC+gXgMAL6pSkmPqVOnatq0aercubOaNm0qW3X9DxkAcEbEYm+prs+ZrDBQUxGPAcB3VSnpMW/ePC1atEiDBg1yd38AAGeJWAwAvoF4DAC+y68qbyouLtZVV13l7r4AAM4BsRgAfAPxGAB8V5WSHvfff7/S09Pd3RcAwDkgFgOAbyAeA4DvqtLtLYWFhZo/f75WrVqlDh06KCAgwGX/M88845bOAQDOjFgMAL6BeAwAvqtKSY8vv/xSHTt2lCR99dVXLvtYuAkAPINYDAC+gXgMAL6rSkmPDz/80N39AACcI2IxAPgG4jEA+K4qrekBAAAAAADg66o00+NPf/rTb07VW7NmTZU7BAA4O8RiAPAN1RWPn3zySaWmpurBBx/UrFmzJJ1cP+Shhx7S66+/rqKiIiUkJGjOnDmKjIy03pedna0RI0boww8/VIMGDZScnKy0tDTVqVOlS38AqNGqFPnK71ksV1JSoi+++EJfffWVkpOT3dEvAMDvIBYDgG+ojni8efNmvfjii+rQoYNL+dixY/Xf//5XS5culd1u18iRI9W/f399+umnkqTS0lIlJiYqKipK69ev16FDhzR48GAFBAToiSeeqFJfAKAmq1LSY+bMmZWWT5kyRceOHTuvDgEAzg6xGAB8g7vj8bFjxzRw4EC99NJLeuyxx6zy/Px8LViwQOnp6erZs6ckaeHChWrbtq02bNigbt26aeXKldqxY4dWrVqlyMhIdezYUdOnT9eECRM0ZcoUBQYGVmivqKhIRUVF1uuCgoJz7jMA+Cq3rulxzz336J///Kc7DwkAOEfEYgDwDVWNxykpKUpMTFR8fLxLeVZWlkpKSlzKY2Nj1aJFC2VmZkqSMjMz1b59e5fbXRISElRQUKDt27dX2l5aWprsdru1NW/e/Jz7DAC+yq1Jj8zMTNWtW9edhwQAnCNiMQD4hqrE49dff11btmxRWlpahX1Op1OBgYEKDQ11KY+MjJTT6bTqnJrwKN9fvq8yqampys/Pt7b9+/efU58BwJdV6faW/v37u7w2xujQoUP67LPP9Oijj7qlYwCA30YsBgDf4K54vH//fj344IPKyMjwaPI6KChIQUFBHmsPADypSkkPu93u8trPz0+XXHKJpk2bpt69e7ulYwCA30YsBgDf4K54nJWVpdzcXF1xxRVWWWlpqdatW6cXXnhBK1asUHFxsfLy8lxme+Tk5CgqKkqSFBUVpU2bNrkcNycnx9oHABeaKiU9Fi5c6O5+AADOEbEYAHyDu+Jxr169tG3bNpeye++9V7GxsZowYYKaN2+ugIAArV69WklJSZKknTt3Kjs7Ww6HQ5LkcDj0+OOPKzc3VxEREZKkjIwMhYSEKC4uzi39BICa5Lwe1p2VlaWvv/5aktSuXTtdfvnlbukUAODsEYsBwDecbzxu2LChLr30Upey4OBghYeHW+VDhw7VuHHjFBYWppCQEI0aNUoOh0PdunWTJPXu3VtxcXEaNGiQZsyYIafTqYkTJyolJYVbWABckKq0kGlubq569uypLl26aPTo0Ro9erQ6deqkXr166fDhw1XqyJNPPimbzaYxY8ZYZYWFhUpJSVF4eLgaNGigpKQka3peuezsbCUmJqp+/fqKiIjQ+PHjdeLEiSr1AQBqkuqIxQCAc+fJeDxz5kz169dPSUlJ6tGjh6KiovT2229b+/39/bVs2TL5+/vL4XDonnvu0eDBgzVt2jS39gMAaooqJT1GjRqlo0ePavv27Tpy5IiOHDmir776SgUFBRo9evQ5H2/z5s168cUX1aFDB5fysWPH6r333tPSpUu1du1aHTx40GWhqNLSUiUmJqq4uFjr16/X4sWLtWjRIk2aNKkqwwKAGsXdsRgAUDXVGY8/+ugjzZo1y3pdt25dzZ49W0eOHNHx48f19ttvV1irIzo6Wu+//75++eUXHT58WE8//bTq1DmvCd4AUGNVKemxfPlyzZkzR23btrXK4uLiNHv2bH3wwQfndKxjx45p4MCBeumll9SoUSOrPD8/XwsWLNAzzzyjnj17qlOnTlq4cKHWr1+vDRs2SJJWrlypHTt26NVXX1XHjh3Vp08fTZ8+XbNnz1ZxcXFVhgYANYY7YzEAoOqIxwDgu6qU9CgrK1NAQECF8oCAAJWVlZ3TsVJSUpSYmKj4+HiX8qysLJWUlLiUx8bGqkWLFsrMzJR08tnn7du3d3kWeUJCggoKCrR9+/YztllUVKSCggKXDQBqGnfGYgBA1RGPAcB3VSnp0bNnTz344IM6ePCgVfbDDz9o7Nix6tWr11kf5/XXX9eWLVuUlpZWYZ/T6VRgYKDL47gkKTIyUk6n06pzasKjfH/5vjNJS0uT3W63tubNm591nwHAV7grFgMAzg/xGAB8V5WSHi+88IIKCgrUsmVLtW7dWq1bt1ZMTIwKCgr0/PPPn9Ux9u/frwcffFBLlixR3bp1q9KNKktNTVV+fr617d+/36PtA4A7uCMWAwDOH/EYAHxXlVY0at68ubZs2aJVq1bpm2++kSS1bdu2wi0qvyUrK0u5ubm64oorrLLS0lKtW7dOL7zwglasWKHi4mLl5eW5zPbIycmxFmuKiorSpk2bXI5b/nSX0xd0OlVQUBCP7AJQ47kjFgMAzh/xGAB81znN9FizZo3i4uJUUFAgm82m66+/XqNGjdKoUaPUpUsXtWvXTh9//PFZHatXr17atm2bvvjiC2vr3LmzBg4caP07ICBAq1evtt6zc+dOZWdny+FwSJIcDoe2bdum3Nxcq05GRoZCQkIUFxd3LkMDgBrDnbEYAFB1xGMA8H3nNNNj1qxZGjZsmEJCQirss9vt+vOf/6xnnnlG11xzze8eq2HDhrr00ktdyoKDgxUeHm6VDx06VOPGjVNYWJhCQkI0atQoORwOdevWTZLUu3dvxcXFadCgQZoxY4acTqcmTpyolJQUZnIAqLXcGYsBAFVHPAYA33dOMz22bt2qG2644Yz7e/furaysrPPuVLmZM2eqX79+SkpKUo8ePRQVFaW3337b2u/v769ly5bJ399fDodD99xzjwYPHqxp06a5rQ8A4Gs8HYsBAJUjHgOA7zunmR45OTmVPo7LOlidOjp8+HCVO/PRRx+5vK5bt65mz56t2bNnn/E90dHRev/996vcJgDUNNUdiwEAZ4d4DAC+75xmevzhD3/QV199dcb9X375pZo2bXrenQIAnBmxGAB8A/EYAHzfOSU9+vbtq0cffVSFhYUV9v3666+aPHmy+vXr57bOAQAqIhYDgG8gHgOA77MZY8zZVs7JydEVV1whf39/jRw5Updccokk6ZtvvtHs2bNVWlqqLVu2KDIysto6XB0KCgpkt9uVn59f6UJUFyKbrXqOe6azzTa1eho0k8/69AZ8UmXxiVjsbdUUIFV5vPJkPCYWA2dGPIYnEY+BylUlPp3Tmh6RkZFav369RowYodTUVJXnS2w2mxISEjR79uwaF9QBoKYhFgOAbyAeA4DvO6ekh/S/hUN//vln7d69W8YYtWnTRo0aNaqO/gEAKkEsBgDfQDwGAN92zkmPco0aNVKXLl3c2RcAwDkiFgOAbyAeA4BvOqeFTAEAtc/cuXPVoUMHhYSEKCQkRA6HQx988IG1v7CwUCkpKQoPD1eDBg2UlJSknJwcl2NkZ2crMTFR9evXV0REhMaPH68TJ054eigAAACAC5IeAHCBu+iii/Tkk08qKytLn332mXr27Kmbb75Z27dvlySNHTtW7733npYuXaq1a9fq4MGD6t+/v/X+0tJSJSYmqri4WOvXr9fixYu1aNEiTZo0yVtDAgAAACSdx+0tAIDa4cYbb3R5/fjjj2vu3LnasGGDLrroIi1YsEDp6enq2bOnJGnhwoVq27atNmzYoG7dumnlypXasWOHVq1apcjISHXs2FHTp0/XhAkTNGXKFAUGBnpjWAAAAAAzPQAA/1NaWqrXX39dx48fl8PhUFZWlkpKShQfH2/ViY2NVYsWLZSZmSlJyszMVPv27V2eUJCQkKCCggJrtkhlioqKVFBQ4LIBAAAA7kTSAwCgbdu2qUGDBgoKCtIDDzygd955R3FxcXI6nQoMDFRoaKhL/cjISDmdTkmS0+ms8EjG8tfldSqTlpYmu91ubc2bN3fvoAAAAHDBI+kBANAll1yiL774Qhs3btSIESOUnJysHTt2VGubqampys/Pt7b9+/dXa3sAAAC48LCmBwBAgYGB+uMf/yhJ6tSpkzZv3qxnn31Wd955p4qLi5WXl+cy2yMnJ0dRUVGSpKioKG3atMnleOVPdymvU5mgoCAFBQW5eSQAAADA/zDTAwBQQVlZmYqKitSpUycFBARo9erV1r6dO3cqOztbDodDkuRwOLRt2zbl5uZadTIyMhQSEqK4uDiP9x0AAAAox0wPALjApaamqk+fPmrRooWOHj2q9PR0ffTRR1qxYoXsdruGDh2qcePGKSwsTCEhIRo1apQcDoe6desmSerdu7fi4uI0aNAgzZgxQ06nUxMnTlRKSgozOQAAAOBVJD0A4AKXm5urwYMH69ChQ7Lb7erQoYNWrFih66+/XpI0c+ZM+fn5KSkpSUVFRUpISNCcOXOs9/v7+2vZsmUaMWKEHA6HgoODlZycrGnTpnlrSAAAAIAkkh4AcMFbsGDBb+6vW7euZs+erdmzZ5+xTnR0tN5//313dw0AAAA4L6zpAQAAAAAAaiWSHgAAAAAAoFYi6QEAAAAAAGolkh4AAAAAAKBWIukBAAAAAABqJZIeAAAAAACgViLpAQAAAPiAuXPnqkOHDgoJCVFISIgcDoc++OADa39hYaFSUlIUHh6uBg0aKCkpSTk5OS7HyM7OVmJiourXr6+IiAiNHz9eJ06c8PRQAMBnkPQAAAAAfMBFF12kJ598UllZWfrss8/Us2dP3Xzzzdq+fbskaezYsXrvvfe0dOlSrV27VgcPHlT//v2t95eWlioxMVHFxcVav369Fi9erEWLFmnSpEneGhIAeF0db3cAAACguqW3a1ctx737///PKOAON954o8vrxx9/XHPnztWGDRt00UUXacGCBUpPT1fPnj0lSQsXLlTbtm21YcMGdevWTStXrtSOHTu0atUqRUZGqmPHjpo+fbomTJigKVOmKDAwsNJ2i4qKVFRUZL0uKCiovkECgIcx0wMAAADwMaWlpXr99dd1/PhxORwOZWVlqaSkRPHx8Vad2NhYtWjRQpmZmZKkzMxMtW/fXpGRkVadhIQEFRQUWLNFKpOWlia73W5tzZs3r76BAYCHkfQAAAAAfMS2bdvUoEEDBQUF6YEHHtA777yjuLg4OZ1OBQYGKjQ01KV+ZGSknE6nJMnpdLokPMr3l+87k9TUVOXn51vb/v373TsoAPAibm8BAAAAfMQll1yiL774Qvn5+XrzzTeVnJystWvXVmubQUFBCgoKqtY2AMBbvDrTgxWqAQAAgP8JDAzUH//4R3Xq1ElpaWm67LLL9OyzzyoqKkrFxcXKy8tzqZ+Tk6OoqChJUlRUVIVr5fLX5XUA4ELj1aQHK1QDAAAAZ1ZWVqaioiJ16tRJAQEBWr16tbVv586dys7OlsPhkCQ5HA5t27ZNubm5Vp2MjAyFhIQoLi7O430HAF/g1dtbvLVCNQAAAOBrUlNT1adPH7Vo0UJHjx5Venq6PvroI61YsUJ2u11Dhw7VuHHjFBYWppCQEI0aNUoOh0PdunWTJPXu3VtxcXEaNGiQZsyYIafTqYkTJyolJYXbVwBcsHxmIVNPrlBdVFSkgoIClw0AAADwptzcXA0ePFiXXHKJevXqpc2bN2vFihW6/vrrJUkzZ85Uv379lJSUpB49eigqKkpvv/229X5/f38tW7ZM/v7+cjgcuueeezR48GBNmzbNW0MCAK/z+kKm27Ztk8PhUGFhoRo0aGCtUP3FF19U2wrVaWlpmjp1qnsHAgAAAJyHBQsW/Ob+unXravbs2Zo9e/YZ60RHR+v99993d9cAoMby+kyP8hWqN27cqBEjRig5OVk7duyo1jZ5LBcAAAAAALWf12d6lK9QLUmdOnXS5s2b9eyzz+rOO++0Vqg+dbbH6StUb9q0yeV4Z7NCNY/lAgAAAACg9vP6TI/TsUI1AAAAAABwB6/O9GCFagAAAAAAUF28mvQoX6H60KFDstvt6tChQ4UVqv38/JSUlKSioiIlJCRozpw51vvLV6geMWKEHA6HgoODlZyczArVAAAAAADAu0kPVqgGAAAAAADVxefW9AAAAAAAAHAHkh4AAAAAAKBWIukBAAAAAABqJZIeAAAAAACgViLpAQAAAAAAaiWSHgAAAAAAoFYi6QEAAAAAAGolkh4AAAAAAKBWquPtDgAAAACAL7PZque4xlTPcQH8D0kPAAAAAADOUzXlxkRu7PyQ9AAA1Hz8CQ4AAACVYE0PAAAAAABQK5H0AAAAAAAAtRJJDwAAAAAAUCuR9ACAC1xaWpq6dOmihg0bKiIiQrfccot27tzpUqewsFApKSkKDw9XgwYNlJSUpJycHJc62dnZSkxMVP369RUREaHx48frxIkTnhwKAAAA4IKkR41iq6YNwIVs7dq1SklJ0YYNG5SRkaGSkhL17t1bx48ft+qMHTtW7733npYuXaq1a9fq4MGD6t+/v7W/tLRUiYmJKi4u1vr167V48WItWrRIkyZN8saQAAAAAEk8vQUALnjLly93eb1o0SJFREQoKytLPXr0UH5+vhYsWKD09HT17NlTkrRw4UK1bdtWGzZsULdu3bRy5Urt2LFDq1atUmRkpDp27Kjp06drwoQJmjJligIDA70xNAAAAFzgmOkBAHCRn58vSQoLC5MkZWVlqaSkRPHx8Vad2NhYtWjRQpmZmZKkzMxMtW/fXpGRkVadhIQEFRQUaPv27ZW2U1RUpIKCApcNAAAAcCeSHgAAS1lZmcaMGaOrr75al156qSTJ6XQqMDBQoaGhLnUjIyPldDqtOqcmPMr3l++rTFpamux2u7U1b97czaMBAADAhY6kBwDAkpKSoq+++kqvv/56tbeVmpqq/Px8a9u/f3+1twkAAIALC2t6AAAkSSNHjtSyZcu0bt06XXTRRVZ5VFSUiouLlZeX5zLbIycnR1FRUVadTZs2uRyv/Oku5XVOFxQUpKCgIDePAgAAAPgfZnoAwAXOGKORI0fqnXfe0Zo1axQTE+Oyv1OnTgoICNDq1autsp07dyo7O1sOh0OS5HA4tG3bNuXm5lp1MjIyFBISori4OM8MBAAAADgNMz0A4AKXkpKi9PR0/fvf/1bDhg2tNTjsdrvq1asnu92uoUOHaty4cQoLC1NISIhGjRolh8Ohbt26SZJ69+6tuLg4DRo0SDNmzJDT6dTEiROVkpLCbA4AAAB4DUkPALjAzZ07V5J03XXXuZQvXLhQQ4YMkSTNnDlTfn5+SkpKUlFRkRISEjRnzhyrrr+/v5YtW6YRI0bI4XAoODhYycnJmjZtmqeGAQAAAFRA0gMALnDGmN+tU7duXc2ePVuzZ88+Y53o6Gi9//777uwaAAAAcF5Y0wMAAADwAWlpaerSpYsaNmyoiIgI3XLLLdq5c6dLncLCQqWkpCg8PFwNGjRQUlKStXB0uezsbCUmJqp+/fqKiIjQ+PHjdeLECU8OBQB8BkkPAAAAwAesXbtWKSkp2rBhgzIyMlRSUqLevXvr+PHjVp2xY8fqvffe09KlS7V27VodPHhQ/fv3t/aXlpYqMTFRxcXFWr9+vRYvXqxFixZp0qRJ3hgSAHgdt7cAAADUYLZqOu7v3/gGd1u+fLnL60WLFikiIkJZWVnq0aOH8vPztWDBAqWnp6tnz56STq6/1LZtW23YsEHdunXTypUrtWPHDq1atUqRkZHq2LGjpk+frgkTJmjKlCkKDAz0xtAAwGuY6QEAAAD4oPz8fElSWFiYJCkrK0slJSWKj4+36sTGxqpFixbKzMyUJGVmZqp9+/aKjIy06iQkJKigoEDbt2+vtJ2ioiIVFBS4bABQW5D0AAAAAHxMWVmZxowZo6uvvlqXXnqpJMnpdCowMFChoaEudSMjI63HjTudTpeER/n+8n2VSUtLk91ut7bmzZu7eTQA4D1eTXqwWBMAAABQUUpKir766iu9/vrr1d5Wamqq8vPzrW3//v3V3qZ72KppA1CbeDXpwWJNAAAAgKuRI0dq2bJl+vDDD3XRRRdZ5VFRUSouLlZeXp5L/ZycHEVFRVl1Tv8DYfnr8jqnCwoKUkhIiMsGALWFV5Mey5cv15AhQ9SuXTtddtllWrRokbKzs5WVlSVJ1mJNzzzzjHr27KlOnTpp4cKFWr9+vTZs2CBJ1mJNr776qjp27Kg+ffpo+vTpmj17toqLi705PAAAAOCsGWM0cuRIvfPOO1qzZo1iYmJc9nfq1EkBAQFavXq1VbZz505lZ2fL4XBIkhwOh7Zt26bc3FyrTkZGhkJCQhQXF+eZgQCAD/GpNT1YrAkAAAAXqpSUFL366qtKT09Xw4YN5XQ65XQ69euvv0qS7Ha7hg4dqnHjxunDDz9UVlaW7r33XjkcDnXr1k2S1Lt3b8XFxWnQoEHaunWrVqxYoYkTJyolJUVBQUHeHB4AeIXPPLLW04s1TZ061c0jAAAAOKm6rjMmT55cLceFb5g7d64k6brrrnMpX7hwoYYMGSJJmjlzpvz8/JSUlKSioiIlJCRozpw5Vl1/f38tW7ZMI0aMkMPhUHBwsJKTkzVt2jRPDQMAfIrPJD3KF2v65JNPqr2t1NRUjRs3znpdUFDAKtUAAADwKmPM79apW7euZs+erdmzZ5+xTnR0tN5//313dg0AaiyfSHqUL9a0bt26My7WdOpsj9MXa9q0aZPL8c5msSam9wEAAAAAULt5dU0PFmsCAAAAAADVxaszPVJSUpSenq5///vf1mJN0slFmurVq+eyWFNYWJhCQkI0atSoMy7WNGPGDDmdThZrAjykup5k//uTewEAAADg93k16cFiTQAAAAAAoLp4NenBYk0AAAAAAKC6eHVNDwAAAAAAgOpC0gMAAAAAANRKJD0AAAAAAECtRNIDAAAAAADUSl5dyBQAAFy4bLbqefD12SyUDgAALgzM9AAAAAAAALUSSQ8AAAAAAFArkfQAAAAAAAC1EkkPAAAAAABQK5H0AAAAAAAAtRJPbwEAAAAAeER6u3bVcty7t2+vluOi5iPpAVQzAjsAAAAAeAe3twAAAAAAgFqJpAcAAAAAAKiVSHoAAAAAAIBaiaQHAAAAAAColUh6AAAAAACAWomkBwAAAAAAqJV4ZC0AAAAAXKBsNlu1HNcYUy3HBc4VMz0AAAAAAECtRNIDAAAAAADUSiQ9AAAAAABArUTSAwCgdevW6cYbb1SzZs1ks9n07rvvuuw3xmjSpElq2rSp6tWrp/j4eO3atculzpEjRzRw4ECFhIQoNDRUQ4cO1bFjxzw4CgAAAMAVSQ8AgI4fP67LLrtMs2fPrnT/jBkz9Nxzz2nevHnauHGjgoODlZCQoMLCQqvOwIEDtX37dmVkZGjZsmVat26dhg8f7qkhAAAAABXw9BZccGrzCtVTp06tluNOnjy5Wo4L39GnTx/16dOn0n3GGM2aNUsTJ07UzTffLEl6+eWXFRkZqXfffVcDBgzQ119/reXLl2vz5s3q3LmzJOn5559X37599fTTT6tZs2YVjltUVKSioiLrdUFBQTWMDAAAABcyZnoAAH7T3r175XQ6FR8fb5XZ7XZ17dpVmZmZkqTMzEyFhoZaCQ9Jio+Pl5+fnzZu3FjpcdPS0mS3262tefPm1TsQAAAAXHBIegAAfpPT6ZQkRUZGupRHRkZa+5xOpyIiIlz216lTR2FhYVad06Wmpio/P9/a9u/fXw29BwAAwIWMpAcAwCuCgoIUEhLisgHAhYxFpQHA/Uh6AAB+U1RUlCQpJyfHpTwnJ8faFxUVpdzcXJf9J06c0JEjR6w6AIDfxqLSAOB+Xk16kM0GAN8XExOjqKgorV692iorKCjQxo0b5XA4JEkOh0N5eXnKysqy6qxZs0ZlZWXq2rWrx/sMADVRnz599Nhjj+nWW2+tsO/0RaU7dOigl19+WQcPHrSuocsXlf7HP/6hrl27qnv37nr++ef1+uuv6+DBgx4eDQD4Bq8mPchmA4BvOHbsmL744gt98cUXkk4uXvrFF18oOztbNptNY8aM0WOPPab//Oc/2rZtmwYPHqxmzZrplltukSS1bdtWN9xwg4YNG6ZNmzbp008/1ciRIzVgwIBKn9wCADg31bWotHTyaVoFBQUuGwDUFl59ZK03HpHoVtX06FP5wKNPAVxYPvvsM/3pT3+yXo8bN06SlJycrEWLFumRRx7R8ePHNXz4cOXl5al79+5avny56tata71nyZIlGjlypHr16iU/Pz8lJSXpueee8/hYAKA2qq5FpaWTT9OqrsfeA4C3eTXp8Vt+L5s9YMCA381mVzY1UDqZzS4qKrJek80GcKG77rrrZH4j4Wqz2TRt2jRNmzbtjHXCwsKUnp5eHd0DAFSj1NRUK9ktnbw25jHiAGoLn13ItLqz2Xa73doI6gAAAPBl1bmoNE/TAlCb+WzSozqlpqYqPz/f2vbv3+/tLgEAAABnxKLSAFA1Pnt7y6nZ7KZNm1rlOTk56tixo1WnqtnsoKAg93caAAAAqKJjx45p9+7d1uvyRaXDwsLUokULa1HpNm3aKCYmRo8++ugZF5WeN2+eSkpKWFQawAXPZ5Mep2azy5Mc5dnsESNGSHLNZnfq1EkS2WwAAADUTDV+UWkW+YePqa4FeidPnlwtx0X18GrSg2w2AAAAcBKLSgOA+3k16VHjs9kAAAAAAMBneTXpQTYbAAAAAABUlwvy6S0AAAAAAKD2I+kBAAAAAABqJZIeAAAAAACgViLpAQAAAAAAaiWSHgAAAAAAoFYi6QEAAAAAAGolkh4AAAAAAKBWIukBAAAAAABqJZIeAAAAAACgViLpAQAAAAAAaqU63u4AAAAAUKl0W/Uc925TPccFAPgcZnoAAAAAAIBaiaQHAAAAAAColbi9BQAqw5RqAAAAoMZjpgcAAAAAAKiVSHoAAAAAAIBaiaQHAAAAAAColUh6AAAAAACAWomkBwAAAAAAqJV4egsAAAAAADizGvxkQ2Z6AAAAAACAWomkBwAAAAAAqJVIegAAAAAAgFqJNT0AAABw1qbaplbLcSebydVyXADAhY2ZHgAAAAAAoFYi6QEAAAAAAGolkh4AAAAAAKBWIukBAAAAAABqJZIeAAAAAACgVuLpLQBqBJ4WAAAAAJzEtfHZqzUzPWbPnq2WLVuqbt266tq1qzZt2uTtLgHABYl4DADeRywGgJNqRdLjX//6l8aNG6fJkydry5Ytuuyyy5SQkKDc3Fxvdw0ALijEYwDwPmIxAPxPrUh6PPPMMxo2bJjuvfdexcXFad68eapfv77++c9/ertrAHBBIR4DgPcRiwHgf2r8mh7FxcXKyspSamqqVebn56f4+HhlZmZW+p6ioiIVFRVZr/Pz8yVJBQUF1dvZs+XxfniuvTMOrbC62vPk2Cpv65fSUo+1V1hYPR+kp78blbVWWE0nyRnH9ku1NHfO3+/y/hljqqM3bnWu8djnY7Hk4Xjs4e9Z5V+0amrL02Or2J4nY7FUO+LxmX9le3BsPhKLT76lZsRjro3d0qDnWuLauFrbqw2xWOLa2LV6FWKxqeF++OEHI8msX7/epXz8+PHmyiuvrPQ9kydPNpLY2NjYasy2f/9+T4TU83Ku8ZhYzMbGVhM3X4/HXBuzsbFdCNu5xOIaP9OjKlJTUzVu3DjrdVlZmY4cOaLw8HDZbDa3t1dQUKDmzZtr//79CgkJcfvxvdkeY6uZ7TG2mtOeMUZHjx5Vs2bN3H5sb/N0LJY4F2tiW55uj7HVzPY80Rbx2H04F2tme4ytZrZX28ZWlVhc45MejRs3lr+/v3JyclzKc3JyFBUVVel7goKCFBQU5FIWGhpaXV20hISEeORE80Z7jK1mtsfYakZ7dru9Wo7rbucaj70ViyXOxZrYlqfbY2w1s73qbqsmxGOujX2jPcZWM9tjbDWjvXONxTV+IdPAwEB16tRJq1evtsrKysq0evVqORwOL/YMAC4sxGMA8D5iMQC4qvEzPSRp3LhxSk5OVufOnXXllVdq1qxZOn78uO69915vdw0ALijEYwDwPmIxAPxPrUh63HnnnTp8+LAmTZokp9Opjh07avny5YqMjPR21ySdnDI4efLkCtMGa0N7jK1mtsfYam57vo547J22PN0eY6uZ7TG2Cwex2HvtMbaa2R5jq7ntnQ2bMT7+3C0AAAAAAIAqqPFregAAAAAAAFSGpAcAAAAAAKiVSHoAAAAAAIBaiaQHAAAAAAColUh64JysW7dOJ06cqFB+4sQJrVu3rtraLS4u1s6dOyttu7qUlpbqiy++0M8//1yt7ezevVsrVqzQr7/+KkmqjrWF9+/frwMHDlivN23apDFjxmj+/Plub0vy/Hly4sQJrVq1Si+++KKOHj0qSTp48KCOHTvm9rYAX+GNeOyNWCx5Jh57IhZLno3H3jhHiMe40HBt7H5cG58/YvFpDNzOz8/P5OTkVCj/8ccfjZ+fn1vaCA0NNY0aNTqrzZ08MbZTHT9+3Nx3333G39/f+Pv7mz179hhjjBk5cqRJS0tza1sPPvig+cc//mGMMebEiRPm6quvNjabzQQHB5sPP/zQrW0Zc/Iz69Wrl7HZbMbPz88a27333mvGjRvn1ra6d+9uXn75ZWOMMYcOHTIhISHG4XCYxo0bm6lTp7q1LWM8e558//33JjY21tSvX9/lHBk9erT585//7Na2UPNU97norVhsjGe/Z56MxcZ4Nh57MhYb49l47Onf2cRjnAnXxu7DtbF7cG18Yanj7aRLbWTOkI0sKipSYGCgW9qYNWuWW45zrowxstlsFcp/+uknBQcHu7291NRUbd26VR999JFuuOEGqzw+Pl5TpkzRX/7yF7e19eabb+qee+6RJL333nvau3evvvnmG73yyiv661//qk8//dRtbUnS2LFjVadOHWVnZ6tt27ZW+Z133qlx48bp73//u9va+uqrr3TllVdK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nffxvXWe7NmzRyEhIRXKQ0JC9N1330mS2rRpox9//NFtbR4/ftwli13uyJEjbrn3H+fH0/HYU7FY8r14XB2xWPJsPPZ0LJaqNx578xzxdDwmFvs2ro09i2vjc8e18YVzbczTW2owf39/HTp0SE2aNNETTzyhtLQ0/fLLL5KkoKAgPfzww5o+fbqXe3l+CgoKXF4bY3To0CFNmTJF33zzjb744gu3tTVy5Ej94x//0J/+9KcKizVJ0sKFC93WliRdfvnluuyyyzR//nwFBgZKkkpKSjRs2DBt3bpVn3/+uT799FPdc8892rt373m19dJLL2nEiBFq3LixoqKiKixEtWXLlvM6vjd1795dDRs21Msvv2w9U/3w4cMaPHiwjh8/rnXr1mnVqlVKSUnRzp073dJm37591alTJ02fPl0NGzbUl19+qejoaA0YMEBlZWV688033dIOagZisXtjseTZeOzJWCwRj90Zj4nFOB3xmGvjs0UsvsCujb06zwTnxWazmZycHOt1UVGR2b59u9m4caM5evRotbSZn59f6VZQUGCKiorc3l5lizXZbDbTokULs379ere21aBBA7Ns2TK3HvO3fPrppyY8PNw0adLE9OrVy/Tq1ctERESY8PBwk5mZaYwx5uWXXzYzZsw477ZatGhhnnzyyfM+ztny5HnyzTffmEsuucQEBgaa1q1bm9atW5vAwEATGxtrLZr2zjvvmJdfftltbW7bts1ERESYG264wQQGBprbbrvNtG3b1kRGRprdu3e7rR3UDN6IxcZ49nvmyVhsjGfjsSdjsTGejcee/p3t6XhMLMbpuDbm2vhscW18YV0bM9OjGlx++eWVPprn1McEDRkyRH/605/Oqx0/Pz/l5ORYGTxP8PPz+83HDl100UUaMmSIJk+ebD2f+XysXbu2QvtNmjTRH//4R9Wp4967s6Kjo7VixQqPPkf66NGjWrJkib799ltJJ6cm3n333WrYsKFb2wkJCdEXX3yhVq1aufW4Z+Lp86SsrEwrV650+Ryvv/56txz7TPLz8/XCCy9o69atOnbsmK644gqlpKSoadOm1dYmzp0n4rE3YnF5u576nnkyFkuej8eeisWSZ+Oxp2Ox5Pl4TCyuGbg25tr4bHFtzLVxdSDpUQ1SU1M1d+5ctW/fXldeeaUkafPmzfryyy81ZMgQ7dixQ6tXr9bbb7+tm2++ucrt+Pn56dJLL/3dAOfO6Vkvv/yy/vrXv2rIkCHW2DZt2qTFixdr4sSJOnz4sJ5++mmNHz9e/+///T+3tesJCxcu1PLly7Vw4cJK70mryYYOHaouXbrogQce8Eh7tfk8Qc3iiXjsjVgs1e7vGfHYPWrzOYKahWvjmvk9Ixa7T20+T2oCkh7VYNiwYWrRokWFhZIee+wx7du3Ty+99JImT56s//73v/rss8+q3I6fn58eeughNWjQ4DfrTZ48ucptnK5Xr17685//rDvuuMOl/I033tCLL76o1atX65VXXtHjjz+ub7755rzbW7x4sRo3bqzExERJ0iOPPKL58+crLi5Or732WqWLHVXV5Zdfbj3CqmXLlhUWa6que/t27Nih7OxsFRcXu5TfdNNNbmsjLS1NzzzzjBITE9W+ffsKYxs9erTb2pI8f54cP35ca9eurfRzdPfYyuXl5WnTpk2VLn41ePDgamkT584T8dgbsVjy7PfMk7FY8k489kQsljwbjz0diyXPx2Nicc3AtTHXxueCa2Oujd2NpEc1sNvtysrK0h//+EeX8t27d6tTp07Kz8/XN998oy5duujo0aNVbsfPz09Op1MRERHn2+WzVq9ePX355Zdq06aNS/muXbt02WWX6ZdfftHevXvVrl07a+Go83HJJZdo7ty56tmzpzIzM9WrVy/NmjVLy5YtU506ddy6avTUqVN/c7+7/8Py3Xff6dZbb9W2bdtks9msZ9eXT30rLS11W1sxMTFn3Gez2ayVnN3Fk+fJ559/rr59++qXX37R8ePHFRYWph9//FH169dXRESE28cmSe+9954GDhyoY8eOKSQkpMLiV0eOHHF7m6gaT8Rjb8RiybPfM0/GYsmz8diTsVjybDz29O9sT8djYnHNwbUx18Zng2tjro2rjTcWEqntIiIizOLFiyuUL1682ERERBhjjNm+fbtp3LjxebXj5+fnsliTJ7Rp08ZMmDChQvmECRPMxRdfbIwxZvPmzaZZs2Zuaa9evXpm3759xhhjHnnkETNo0CBjjDFfffXVeX9+3tavXz9z8803m8OHD5sGDRqYHTt2mI8//thceeWVZt26dd7u3nnx5Hly7bXXmmHDhpnS0lLrueDZ2dmmR48e5q233jrv41emTZs25sEHHzTHjx+vluPDfTwRj70Ri43x7PeMWFwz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6teiS5cuMDU1xYwZM7RGPoUQSElJAfC/kcpnjxFCqF/zfA8fPsSjR480tlWoUAF2dnbq+SpatmwJc3NzLFmyRON8q1atQlpamsbPp6jy25nP3NwcgYGBEELgyZMnr3y+9u3b4/jx4zh69Kh6W2ZmJlauXIny5csjMDDwlc8JAFFRUbh7967W9oSEBFy6dEl96aGHhwdq1KiBtWvXaryXLly4gN27d6vf48DT1zctLQ3nzp1Tb7t16xa2bt2qVedV3puFqVu3LkqVKoVPP/0UpUuXRtWqVQE8HQw5duwYDh48qHGVBwB0794dR48exa5du7TOl5qaipycHADaP0cTExMEBwcDgPr9kz/YU9znQfqFGS8NZnzR6CrjX+TevXvo2bMncnNzMXnyZPX27t2747///sPXX3+t9T1ZWVkvvJWxsDws6OeZnZ2NL7/8sjhPgSTEzJMGM69odJ153t7eaNSoEX788Ud899138PX1Rf369V/7fC1atICZmRmWL1+usf3595Uu5F/lMX78eHTr1k3j0b17dzRp0qTAW1xeV1H7yK/CxcUFjRs3xurVq5GYmKix79n3qKmpqdbvydKlS18rL3ilh0QqVKiAjRs3okePHqhSpQrCwsJQrVo1ZGdn48iRI/jpp5/Qt29fAED16tURHh6OlStXqi/xPH78ONauXYvOnTujWbNm6vO+//77GDJkCLp27YpWrVohKioKu3btgrOz82u3tVatWli+fDlmz54Nf39/uLq6qicke17Hjh3RrFkzTJ48GdevX0f16tWxe/du/PLLL/jwww9RoUKF125HQQIDA9G+fXt88803mDp1KipUqIDZs2dj4sSJuH79Ojp37gw7OzvEx8dj69atGDRoEMaOHYuAgABUqFABY8eOxX///Qd7e3v8/PPPWqOtV69eRYsWLdC9e3cEBgbCzMwMW7duRXJyMt59910AT38RJ06ciBkzZqBt27bo1KkTrly5gi+//BK1a9fWmHSoqFq3bg13d3c0aNAAbm5uuHz5MpYtW4YOHToUeaKwZ3300Uf4/vvv0a5dO4wYMQKlS5fG2rVrER8fj59//lljoqpXsWfPHkyfPh2dOnVCvXr1YGtri2vXrmH16tV4/PgxPv74Y/Wxn332Gdq1a4fQ0FAMGDAAWVlZWLp0KRwcHDSOe/fddzFhwgS8/fbbGDFiBB4+fIjly5ejUqVKWpMQ1apVC3v37sWCBQvg6ekJX19f1K1b95Weg7W1NWrVqoVjx46hY8eO6r8ANW7cGJmZmcjMzNQa9Bg3bhx+/fVXvPnmm+jbty9q1aqFzMxMnD9/Hps3b8b169fh7OyM999/H/fu3UPz5s1Rrlw5JCQkYOnSpahRo4b6r1s1atSAqakpPv30U6SlpcHCwgLNmzeHq6vrKz0P0i/MeGkw44tGVxmf7+rVq/juu+8ghEB6ejqioqLw008/ISMjAwsWLEDbtm3Vx/bp0webNm3CkCFDcODAATRo0AC5ubmIjo7Gpk2bsGvXLrzxxhsF1iksD+vXrw8nJyeEh4djxIgRUKlUWL9+vV7esmCsmHnSYOYVja4zD3h6i8ugQYNw8+ZNjYHd1+Hm5oaRI0fiiy++QKdOndC2bVtERUVhx44dcHZ21ulVvxs2bECNGjUKvbWwU6dOGD58OE6fPo2aNWsWu15R+8ivasmSJWjYsCFq1qyJQYMGwdfXF9evX8f27dtx9uxZAE+vOFu/fj0cHBwQGBiIo0ePYu/evShTpsyrP5FXWuuFXurq1ati4MCBonz58sLc3FzY2dmJBg0aiKVLl2oswfbkyRMxY8YM4evrK0qVKiW8vLzExIkTtZZpy83NFRMmTBDOzs7C2tpatGnTRsTGxha6tNeJEyc0vr+gZZKSkpJEhw4dhJ2dnQDw0mW+Hjx4IEaNGiU8PT1FqVKlRMWKFcVnn32msaSQEK++tFdhx/75559ayyX9/PPPomHDhsLGxkbY2NiIgIAAERERobH81KVLl0TLli2Fra2tcHZ2FgMHDhRRUVEaSyTdvXtXREREiICAAGFjYyMcHBxE3bp1xaZNm7TasWzZMhEQECBKlSol3NzcxAcffKCxfvqLnsfzy7SuWLFCNG7cWJQpU0ZYWFiIChUqiHHjxom0tLSXvlYoZHnBuLg40a1bN+Ho6CgsLS1FnTp1xO+//65xTP7P/6effnppHSGEuHbtmpg2bZqoV6+ecHV1FWZmZsLFxUV06NBBY8m5fHv37hUNGjQQVlZWwt7eXnTs2FFcunRJ67jdu3eLatWqCXNzc1G5cmXx3XffFbhkbXR0tGjcuLGwsrLSWPIr/9g7d+5oHJ//vo+Pj9fYnr882aeffqqx3d/fXwAQcXFxWm188OCBmDhxovD39xfm5ubC2dlZ1K9fX3z++efqNew3b94sWrduLVxdXYW5ubnw9vYWgwcPFrdu3dI419dffy38/PyEqakpl681MMx4ZrwQJTfj8+vlP0xMTISjo6MICQkRI0eOFBcvXizwe7Kzs8Wnn34qqlatKiwsLISTk5OoVauWmDFjhsZzfP59K0TheXj48GFRr149YWVlJTw9PcX48ePFrl27mJl6hpnHzBOiZGdevnv37gkLCwsBoMC+an7bClqy9vn+pxBC5OTkiKlTpwp3d3dhZWUlmjdvLi5fvizKlCkjhgwZotXm55esLcrr/LxTp04JAGLq1KmFHnP9+nUBQIwaNUp9ThsbG63jCmuDj4+PxjLLQhStj5y/LG1ByycXtGStEEJcuHBBvP322+qfeeXKlTWe2/3790W/fv2Es7OzsLW1FW3atBHR0dEFfta8jEoIDqsTERERERERva7U1FQ4OTlh9uzZxb6ahKTFOT2IiIiIiIiIiigrK0trW/68Nk2bNpW3MfRSnNODiIiIiIiIqIh+/PFHfPvtt2jfvj1sbW1x6NAhfP/992jdunWhS8mScjjoQURERERERFREwcHBMDMzw/z585Genq6e3HT27NlKN40KwDk9iIiIiIiIiMggcU4PIiIiIiIiIjJIvL0FQF5eHm7evAk7OzudrqtMRPSqhBB48OABPD09JVmnXp8xi4lInzGPiYiU9zpZzEEPADdv3oSXl5fSzSAiKtSNGzdQrlw5pZuhU8xiIioJmMdERMp7lSzmoAcAOzs7AE9fOHt7e4VbQ0T0P+np6fDy8lLnlCFjFhORPmMeExEp73WymIMegPqyPXt7ewY7EeklY7i8mFlMRCUB85iISHmvksWGfUMiERERERERERktDnoQERERERERkUHioAcRERERERERGSS9GfSYN28eVCoVPvzwQ/W2R48eISIiAmXKlIGtrS26du2K5ORkje9LTExEhw4dYG1tDVdXV4wbNw45OTkyt56IiIiIiIiI9I1eDHqcOHECK1asQHBwsMb2UaNG4bfffsNPP/2EgwcP4ubNm+jSpYt6f25uLjp06IDs7GwcOXIEa9euxbfffotp06bJ/RSIiIiIiIiISM8oPuiRkZGBXr164euvv4aTk5N6e1paGlatWoUFCxagefPmqFWrFtasWYMjR47g2LFjAIDdu3fj0qVL+O6771CjRg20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CwsLKZpPRERERERERHpK8dtbzM3N4e/vj1q1amHu3LmoXr06Fi9eXOCxdevWBQDExsYCANzd3ZGcnKxxTP7Xhc0DQkRERERERETGQfFBj+fl5eVpTDL6rLNnzwIAPDw8AAChoaE4f/48bt++rT5mz549sLe3V98iQ0RERERERETGSdHbWyZOnIh27drB29sbDx48wMaNG/Hnn39i165diIuLw8aNG9G+fXuUKVMG586dw6hRo9C4cWMEBwcDAFq3bo3AwED06dMH8+fPR1JSEqZMmYKIiAjevkJERERERERk5BQd9Lh9+zbCwsJw69YtODg4IDg4GLt27UKrVq1w48YN7N27F4sWLUJmZia8vLzQtWtXTJkyRf39pqam+P333/HBBx8gNDQUNjY2CA8Px8yZMxV8VkRERERERESkDxQd9Fi1alWh+7y8vHDw4MGXnsPHxwd//PGHlM0iIiIiIiIiIgOgd3N6EBERERERERFJgYMeRERERERERGSQOOhBRERERERERAaJgx5EREREREREZJA46EFEREREREREBomDHkRERERERERkkDjoQUREREREREQGiYMeRERERERERGSQOOhBRERERERERAaJgx5ERERERCXExx9/DJVKpfEICAhQ73/06BEiIiJQpkwZ2NraomvXrkhOTlawxUREyuKgBxERERFRCVK1alXcunVL/Th06JB636hRo/Dbb7/hp59+wsGDB3Hz5k106dJFwdYSESnLTOkGEBERERFR0ZmZmcHd3V1re1paGlatWoWNGzeiefPmAIA1a9agSpUqOHbsGOrVqyd3U4mIFMcrPYiIiIiISpCYmBh4enrCz88PvXr1QmJiIgDg1KlTePLkCVq2bKk+NiAgAN7e3jh69Gih53v8+DHS09M1HkREhoKDHkREREREJUTdunXx7bffYufOnVi+fDni4+PRqFEjPHjwAElJSTA3N4ejo6PG97i5uSEpKanQc86dOxcODg7qh5eXl46fBRGRfHh7CxERERFRCdGuXTv1v4ODg1G3bl34+Phg06ZNsLKyeq1zTpw4EaNHj1Z/nZ6ezoEPIjIYvNKDiIiIiKiEcnR0RKVKlRAbGwt3d3dkZ2cjNTVV45jk5OQC5wDJZ2FhAXt7e40HEZGh4KAHEREREVEJlZGRgbi4OHh4eKBWrVooVaoU9u3bp95/5coVJCYmIjQ0VMFWEhEph7e3EBERERGVEGPHjkXHjh3h4+ODmzdvYvr06TA1NUXPnj3h4OCAAQMGYPTo0ShdujTs7e0xfPhwhIaGcuUWIjJaHPQgIiIiIioh/v33X/Ts2RMpKSlwcXFBw4YNcezYMbi4uAAAFi5cCBMTE3Tt2hWPHz9GmzZt8OWXXyrcaiIi5XDQg4iIiIiohPjhhx9euN/S0hKRkZGIjIyUqUVERPqNc3oQERERERERkUHioAcRERERERERGSQOehARERERERGRQeKgBxEREREREREZJA56EBEREREREZFB4qAHERERERERERkkDnoQERERERERkUHioAcRERERERERGSQOehARERERERGRQeKgBxEREREREREZJA56EBEREREREZFBUnTQY/ny5QgODoa9vT3s7e0RGhqKHTt2qPc/evQIERERKFOmDGxtbdG1a1ckJydrnCMxMREdOnSAtbU1XF1dMW7cOOTk5Mj9VIiIiIiIiIhIzyg66FGuXDnMmzcPp06dwsmTJ9G8eXO89dZbuHjxIgBg1KhR+O233/DTTz/h4MGDuHnzJrp06aL+/tzcXHTo0AHZ2dk4cuQI1q5di2+//RbTpk1T6ikRERERERERkZ4wU7J4x44dNb6eM2cOli9fjmPHjqFcuXJYtWoVNv4fe/cdFsW1/w/8vYt0KaJSVEDsoGKLhRRji1iiMXpTjS1Go8ESiUZN7CV6jbETS2Js0Rhj1FxNggVbVGyoWFHBAomChQCCigjn94c/9psNYGHPzOwu79fz7HPZmXE+Z7m77z05zJyzZg1atWoFAFi2bBkCAwNx8OBBNGvWDNu2bcPZs2exY8cOeHl5oX79+pg8eTJGjhyJCRMmwM7OrtC62dnZyM7ONjzPyMhQ7kUSERERERERkSbMZk6P3NxcrF27FllZWQgJCUFMTAxycnLQpk0bwzG1atWCn58foqOjAQDR0dGoW7cuvLy8DMeEhoYiIyPDcLVIYaZNmwY3NzfDw9fXV7kXRkRERERERESa0HzQ49SpUyhdujTs7e0xYMAAbNy4EUFBQUhOToadnR3c3d2Njvfy8kJycjIAIDk52WjAI39//r6ijB49Gunp6YZHUlKS3BdFRERERERERJrT9PYWAKhZsyZOnDiB9PR0rF+/Hr169cKePXsUrWlvbw97e3tFaxARERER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1atRrlw51KlTB6NHj8bdu3cN+6Kjo1G3bl14eXkZtoWGhiIjIwNnzpwptM60adPg5uZmePj6+irwaoiIiIiIiIhIS2YzkWleXh4+/vhjvPDCC0YTNL377rvw9/dHhQoVcPLkSYwcORLnz5833JuYnJxsNOABwPA8OTm50FqjR49GeHi44XlGRgYHPoiIiIiIiIisjNkMeoSFheH06dPYt2+f0fb+/fsbfq5bty58fHzQunVrJCQkoGrVqsWqZW9vD3t7e5PaS0RERERERETmzSxubxk0aBC2bNmCXbt2oVKlSo89tmnTpgCA+Ph4AIC3tzdSUlKMjsl/XtQ8IERERERERERk/TQd9BBCYNCgQdi4cSN27tyJgICAJ/6bEydOAAB8fHwAACEhITh16hRu3LhhOGb79u1wdXVFUFCQIu0mIiIiIiIiIvOn6e0tYWFhWLNmDX755Re4uLgY5uBwc3ODo6MjEhISsGbNGnTo0AFly5bFyZMnMWzYMDRv3hzBwcEAgLZt2yIoKAg9evTAjBkzkJycjDFjxiAsLIy3sBARERERERGVYJpe6bFw4UKkp6ejRYsW8PHxMTx+/PFHAICdnR127NiBtm3bolatWvjkk0/QrVs3bN682XAOGxsbbNmyBTY2NggJCcF7772Hnj17YtKkSVq9LCIiIiIiIiIyA5pe6SGEeOx+X19f7Nmz54nn8ff3x2+//SarWURERERERERkBcxiIlMiIiIiIiIiItk46EFEREREREREVomDHkRERERERERklTjoQURERERERERWiYMeRERERERERGSVOOhBRERERERERFaJgx5EREREREREZJU46EFEREREREREVomDHkRERERERERklTjoQURERERERERWiYMeRERERERERGSVOOhBRERERERERFapWIMeVapUwe3btwtsT0tLQ5UqVUxuFBERPRmzmIjIcjCziYi0UaxBjytXriA3N7fA9uzsbPz1118mN4qIiJ6MWUxEZDmY2URE2ij1LAf/73//M/y8detWuLm5GZ7n5uYiKioKlStXltY4IiIqiFlMRGQ5mNlERNp6pkGPLl26AAB0Oh169epltM/W1haVK1fGV199Ja1xRERUELOYiMhyMLOJiLT1TLe35OXlIS8vD35+frhx44bheV5eHrKzs3H+/Hm8+uqrSrWViIigTBbv3bsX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shAtWrSAEKLI/TqdDpMmTcKkSZNUbBURkfninB5EREREREREZJU46EFEREREREREVsmsBz0mTJhQYIWMWrVqGfbfv38fYWFhKFu2LEqXLo1u3boVWKKLiIiIiIiIiEomsx70AIDatWvj+vXrhse+ffsM+4YNG4bNmzfjp59+wp49e3Dt2jV07dpVw9YSERERERERkbkw+4lMS5UqBW9v7wLb09PTsXTpUqxZswatWrUCACxbtgyBgYE4ePAgmjVrVuQ5s7OzkZ2dbXiekZEhv+FEREREREREpCmzv9Lj4sWLqFChAqpUqYLu3bsjMTERABATE4OcnBy0adPGcGytWrXg5+eH6Ojox55z2rRpcHNzMzx8fX0VfQ1EREREREREpD6zHvRo2rQpli9fjsjISCxcuBCXL1/GSy+9hDt37iA5ORl2dnZwd3c3+jdeXl5ITk5+7HlHjx6N9PR0wyMpKUnBV0FEREREREREWjDr21vat29v+Dk4OBhNmzaFv78/1q1bB0dHx2Kf197eHvb29jKaSERERERERERmyqyv9Pg3d3d31KhRA/Hx8fD29saDBw+QlpZmdExKSkqhc4AQERERERERUcliUYMemZmZSEhIgI+PDxo1agRbW1tERUUZ9p8/fx6JiYkICQnRsJVEREREREREZA7M+vaW4cOHo1OnTvD398e1a9cwfvx42NjY4J133oGbmxv69u2L8PBweHh4wNXVFYMHD0ZISMhjV24hIiIiIiIiopLBrAc9/vzzT7zzzju4ffs2ypcvjxdffBEHDx5E+fLlAQCzZ8+GXq9Ht27dkJ2djdDQUHz99dcat5qIiIiIiIiIzIFZD3qsXbv2sfsdHBwQERGBiIgIlVpERERERERERJbCoub0ICIiIiIiIiJ6Whz0ICIiIiIiIiKrxEEPIiIiIiIiIrJKZj2nBxE9m4kTJypy3vHjxytyXiIiIiIiIiXxSg8iIiIiIiIiskoc9CAiIiIiIiIiq8RBDyIiIiIiIiKySpzTg4iIiIiIiFSxpnZtRc777pkzBbZxvjsCeKUHEREREREREVkpDnoQERERERERkVXi7S1ERIVZo1PmvO8KZc5LREREREQF8EoPIiIiIiIiIrJKHPQgIiIiIiIiIqvE21uIiIiIiIiILMhEnUIr0wjrW5mGV3oQERERERERkVXioAcRERERERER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",
            "text/plain": [
              "<Figure size 1300x1300 with 6 Axes>"
            ]
          },
          "metadata": {},
          "output_type": "display_data"
        }
      ],
      "source": [
        "#get the number of negative reasons\n",
        "data['negativereason'].nunique()\n",
        "\n",
        "NR_Count=dict(data['negativereason'].value_counts(sort=False))\n",
        "def NR_Count(Airline):\n",
        "    if Airline=='All':\n",
        "        a=data\n",
        "    else:\n",
        "        a=data[data['airline']==Airline]\n",
        "    count=dict(a['negativereason'].value_counts())\n",
        "    Unique_reason=list(data['negativereason'].unique())\n",
        "    Unique_reason=[x for x in Unique_reason if str(x) != 'nan']\n",
        "    Reason_frame=pd.DataFrame({'Reasons':Unique_reason})\n",
        "    Reason_frame['count']=Reason_frame['Reasons'].apply(lambda x: count[x])\n",
        "    return Reason_frame\n",
        "def plot_reason(Airline):\n",
        "\n",
        "    a=NR_Count(Airline)\n",
        "    count=a['count']\n",
        "    Index = range(1,(len(a)+1))\n",
        "    plt.bar(Index,count, color=['red','yellow','blue','green','black','brown','gray','cyan','purple','orange'])\n",
        "    plt.xticks(Index,a['Reasons'],rotation=90)\n",
        "    plt.ylabel('Count')\n",
        "    plt.xlabel('Reason')\n",
        "    plt.title('Count of Reasons for '+Airline)\n",
        "\n",
        "plot_reason('All')\n",
        "plt.figure(2,figsize=(13, 13))\n",
        "for i in airlines:\n",
        "    indices= airlines.index(i)\n",
        "    plt.subplot(2,3,indices+1)\n",
        "    plt.subplots_adjust(hspace=0.9)\n",
        "    plot_reason(i)"
      ]
    },
    {
      "cell_type": "markdown",
      "metadata": {
        "id": "X6KgRaTEPZLB"
      },
      "source": [
        "* Customer Service Issue is the main neagtive reason for US Airways,United,American,Southwest,Virgin America\n",
        "* Late Flight is the main negative reason for Delta\n",
        "* Interestingly, Virgin America has the least count of negative reasons (all less than 60)\n",
        "* Contrastingly to Virgin America, airlines like US Airways,United,American have more than 500 negative reasons (Late flight, Customer Service Issue)"
      ]
    },
    {
      "cell_type": "markdown",
      "metadata": {
        "id": "wDDipNSKPo02"
      },
      "source": [
        "## **Is there a relationship between negative sentiments and date?**"
      ]
    },
    {
      "cell_type": "markdown",
      "metadata": {
        "id": "ELrn4eLJPyEi"
      },
      "source": [
        "It will be interesting to see if the date has any effect on the sentiments of the tweets(especially negative !). We can draw various coclusions by visualizing this."
      ]
    },
    {
      "cell_type": "code",
      "execution_count": 89,
      "metadata": {
        "colab": {
          "base_uri": "https://localhost:8080/"
        },
        "id": "9KhrrUrsOh5l",
        "outputId": "e60994a8-6d64-4be3-f573-50d8f4e705b6"
      },
      "outputs": [
        {
          "data": {
            "text/plain": [
              "tweet_created  airline         airline_sentiment\n",
              "2015-02-16     Delta           negative               1\n",
              "                               neutral                1\n",
              "               United          negative               2\n",
              "2015-02-17     Delta           negative             108\n",
              "                               neutral               86\n",
              "                                                   ... \n",
              "2015-02-24     United          neutral               49\n",
              "                               positive              25\n",
              "               Virgin America  negative              10\n",
              "                               neutral                6\n",
              "                               positive              13\n",
              "Length: 136, dtype: int64"
            ]
          },
          "execution_count": 89,
          "metadata": {},
          "output_type": "execute_result"
        }
      ],
      "source": [
        "date = data.reset_index()\n",
        "#convert the Date column to pandas datetime\n",
        "date.tweet_created = pd.to_datetime(date.tweet_created)\n",
        "#Reduce the dates in the date column to only the date and no time stamp using the 'dt.date' method\n",
        "date.tweet_created = date.tweet_created.dt.date\n",
        "date.tweet_created.head()\n",
        "df = date\n",
        "day_df = df.groupby(['tweet_created','airline','airline_sentiment']).size()\n",
        "# day_df = day_df.reset_index()\n",
        "day_df"
      ]
    },
    {
      "cell_type": "markdown",
      "metadata": {
        "id": "tUjzfy0HQJuX"
      },
      "source": [
        "plot this and get better visualization for negative tweets."
      ]
    },
    {
      "cell_type": "code",
      "execution_count": 90,
      "metadata": {
        "colab": {
          "base_uri": "https://localhost:8080/",
          "height": 514
        },
        "id": "otUN8jUSP8LT",
        "outputId": "c76289a3-1a6b-4b5d-920e-eea73d068a73"
      },
      "outputs": [
        {
          "data": {
            "image/png": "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awAAAAAAACVRZmamEhISlJubq8TERK1fv16zZs1S165d9eSTT8rBwUEhISHq0aOHZs+erdq1a+v8+fP6+uuv9cgjj6hZs2Y3HLNatWrasGGDTp48qfLly8vb21u1atVSXFycPv74YzVv3lxff/21vvzySztccelk15cXAAAAAAAAlETr169XQECAqlWrpk6dOun777/XvHnztGbNGjk6OspkMumbb75R27ZtNWjQINWuXVt9+vTR2bNn5efnd9NjDh06VPfcc4+aNWumChUqaMeOHXr44Yc1ZswYjRw5Uo0aNdLOnTs1efLkIr7a0stkGIZh7yLsLTU1Vd7e3kpJSeHhfgAAAAAA+zKZCj62BP9Kn5GRodjYWAUFBeV7zjpQGG6XL0v6RMxYAwAAAAAAAKxAYw0AAAAAAACwAo01AAAAAAAAwAo01gAAAAAAAAAr0FgDAAAAAAAArEBjDQAAAAAAALACjTUAAAAAAADACjTWAAAAAAAAACvQWAMAAAAAAACsQGMNAAAAAACghNiyZYtMJpOSk5PtXUqpQGMNAAAAAADcUUymol2sceHCBQ0fPlxVqlSRq6ur/P39FR4erh07dhTa1yE0NFSjR48utOPZwtSpU9WoUSN7l2EzTvYuAAAAAADwF5b8Fm8YtqsDwD8SERGhrKwsLVu2TNWrV1diYqKio6N18eJFe5eGQsSMNQAAAAAAgEKUnJysH374Qa+++qoeeOABVa1aVffdd58iIyP18MMPS5Li4uLUvXt3eXp6ysvLS7169VJiYqL5GAMHDlSPHj3yHXf06NEKDQ01b9+6daveeustmUwmmUwm/frrr+ax+/btU7NmzeTu7q5WrVrp5MmTkqSUlBQ5Ojrqxx9/lCTl5eXJ19dXLVu2NO/74YcfqnLlyubP586dU69eveTj4yNfX191794937m2bNmi++67Tx4eHvLx8VHr1q119uxZRUVFadq0aTp06JC5xqioqEL4ChcfNNYAAAAAAAAKkaenpzw9PbV69WplZmbesD0vL0/du3fXpUuXtHXrVm3atEm//PKLevfuXeBzvPXWWwoJCdHQoUMVHx+v+Pj4fM2w559/Xm+88YZ+/PFHOTk5afDgwZIkb29vNWrUSFu2bJEkHTlyRCaTSQcOHFBaWpokaevWrWrXrp0kKTs7W+Hh4Spbtqx++OEH7dixQ56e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T57UihUrVK1aNYuuvbjhVlAAAAAAAAA7ePfdd9W3b1+VL19eDRs2VJs2bfToo4+qdevWt91vyZIl6ty5s8qVKydJCg8P19KlSzV16tTb7jd69Gj17NnT/Dk0NFT//e9/JUnbtm1T48aN5e/vry1btqhOnTrasmWL2rVrl2//66pVq6aZM2fqmWee0YIFCyRJTz31lFq1aqX4+HgFBAQoKSlJ33zzjTZv3ixJiouLU61atdSmTRuZTCZVrVq1wF+r4ooZawAAAAAAAHbQtm1b/fLLL4qOjtajjz6qo0eP6v7779eMGTNuuU9ubq6WLVumfv36mdf169dPUVFRysvLu+35mjVrlu9zu3btdOzYMV24cEFbt25VaGioQkNDtWXLFmVnZ2vnzp0KDQ01j9+8ebM6dOigu+++W2XLllX//v118eJF862i9913n+rVq6dly5ZJkj788ENVrVpVbdu2lSQNHDhQBw8e1D333KPnnntOGzdutOjrVRzRWAMAAAAAAChEXl5eSklJuWF9cnKyvL29861zdnbW/fffr4kTJ2rjxo2aPn26ZsyYoaysrJsee8OGDfr999/Vu3dvOTk5ycnJSX369NHZs2cVHR1927o8PDzyfa5fv758fX21devWfI21rVu3au/evcrOzlarVq0kXXtOW9euXdWgQQN9/vnn2rdvn9555x1JylfrU089paioKEnXbgMdNGiQTKZrb1Zt0qSJYmNjNWPGDF29elW9evXSo48+etuaizsaawAAAAAAAIXonnvu0f79+29Yv3//ftWuXfu2+wYHBysnJ0cZGRk33b548WL16dNHBw8ezLf06dPnpi8xuB2TyaT7779fa9as0dGjR9WmTRs1aNBAmZmZ+u9//6tmzZqZm3H79u1TXl6e3njjDbVs2VK1a9fW+fPnbzhmv379dPbsWc2bN0/Hjh3TgAED8m338vJS79699d577+mTTz7R559/rkuXLllUd3HCM9YAAAAAAAAK0fDhwzV//nw999xzeuqpp+Tq6qqvv/5aH330kdauXWseFxoaqscff1zNmjVT+fLldezYMf3nP//RAw88IC8vrxuOe+HCBa1du1ZfffWV7r333nzbnnzyST3yyCO6dOmSfH19C1xraGio/v3vf6tZs2by9PSUdO0W1RUrVmj8+PHmcTVr1lR2drbefvttdevWTTt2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/qdorAEAAAAAABQSJycnPfnkk4qKipJh/N8tpKtWrVJubq4ef/zxW+4bHR2tkydPatOmTVq3bp1SU1PVrVs31a9fX/v379eMGTM0ceLEv60hPT1dr7/+uj744ANt27ZNcXFxGjdu3G33MQxDS5cuVb9+/VSnTh3VrFlTn3322Q3jli1bprvuukt79uzRqFGjNHz4cD322GNq1aqV9u/fr44dO6p///5KT0+XJCUnJ6t9+/Zq3LixfvzxR61fv16JiYnq1avXDcd1cXHRjh07tGjRohvOm5aWpnbt2un333/XV199pUOHDmnChAnKy8szb3/ooYcUHR2tAwcOqFOnTurWrZvi4uL+9uv1T/CMNQAAAAAAgEI0ePBgvfbaa9q6datCQ0MlXZsNFhERcdtnoXl4eOj999+Xi4uLJGnRokUymUx677335ObmpuDgYP3+++8aOnTobc+fnZ2tRYsWqUaNGpKkkSNHavr06bfdZ/PmzUpPTzfPFuvXr58WL16s/v375xvXsGFDvfDCC5KkyMhIvfLKK7rrrrvMNb344otauHChDh8+rJYtW2r+/Plq3LixXn75ZfMxlixZosqVK+vUqVOqXbu2JKlWrVqaPXv2LetbuXKlLly4oL1798rX11eSVLNmzXx1NWzY0Px5xowZ+vLLL/XVV19p5MiRt732f4IZawAAAAAAAIWoTp06atWqlfk5ZWfOnNEPP/xgvg30VurXr29uqknSyZMn1aBBA7m5uZnX3XfffX97fnd3d3NTTZICAgKUlJR0232WLFmi3r17y8np2hysxx9/XDt27NDPP/+cb1yDBg3Mf3Z0dFT58uVVv3598zo/Pz9JMp/v0KFD+v777+Xp6Wle6tSpI0n5jt20adPb1nfw4EE1btzY3FT7X2lpaRo3bpzq1q0rHx8feXp66vjx4zafsUZjDQAAAAAAoJANGTJEn3/+uS5fvqylS5eqRo0aateu3W338fDwKJRzOzs75/tsMpny3Zb6vy5duqQvv/xSCxYskJOTk5ycnHT33XcrJyfnhpcY3OzYf113/SUKf71Fs1u3bjp48GC+5fTp02rbtq15v7+79jJlytx2+7hx4/Tll1/q5Zdf1g8//KCDBw+qfv36BX4JhLVorAEAAAAAABSyXr16ycHBQStXrtTy5cs1ePBgi9/cec899+jIkSPKzMw0r9u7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klDEDh8+rMcee0xLlizRr7/+KunavwVNJpNSU1PtW5wdmAz+NsRtPPbYY3J1ddWHH36oH3/8Ua+88op27NihxMRE+fr66rnnntOECRPk5uZm71JhI926dZOnp6cqVqyoqKgoRUZGavz48XJ0dJRhGDTZSoknn3xSqampGjp0qH777Td99tln6tWrlxYuXKjY2FgNGjRI06ZNU9myZe1dKmxk2LBhiouLU8uWLXXvvffqlVde0f79++Xg4KCmTZtqzpw5atWqlb3LhA2NGjVKO3fuVFBQkGrUqKGrV69q+/bt+v3339WuXTtNmDBBzZo1s3eZsKFVq1bp6tWratGihapWrXrTf//l5eXRaC/Bpk6dqjVr1qhs2bK6ePGi4uPjtXz5cnXt2tXepaEI/etf/9KBAwdUt25d/fjjj6pevbqef/55bdq0SYcPH1ZERIQefvhhfhaUYKNHj9aCBQv04IMP6urVq6pbt64iIiKUmZmpyMhIc7O1tPydQGMNt9WwYUPNnDlT3bp1U4cOHVSpUiX16tVLDRs21Oeff67Zs2dr5syZGjRokL1LhY24urpq3759qlevniZNmqT33ntPzzzzjKZNmyZnZ2eaa6VEuXLltGHDBt13332SpPr168vV1VV9+vRRuXLl9Pzzz6t///567bXX7FwpbMXb21tr165V27ZtJV2bzfrqq6/q0UcfVVRUlDw9PfXhhx/Kw8PDzpXCVry8vPTxxx/roYcekiSlpqbqt99+086dO7VixQp5eHhoyZIlqlixop0rha2UKVNGXl5euvfee9WmTRu1bNlS9erV0913322+s+GNN96Qh4eHnnnmGTtXC1uoUKGCFi1apIiICEnS8OHD9csvv2j16tVydXWVg4ODNm3aJBcXF7Vr187O1cJWfHx8tGrVKnNTJTQ0VNnZ2XJxcZG/v79+/fVXvfPOO2rdurW9S4WNxMTEqGvXrho2bJiys7N14MABZWdn65dffpGzs7M++OADtWzZUk5OTvYutWgYwC1cuXLFePzxx41p06YZOTk5RuXKlY1ff/0135gRI0YY3bp1M5KTk+1UJWxp2bJlRpUqVfKte++994yAgABj6NChRmpqqp0qQ1E6dOiQ0aBBA+PUqVOGYRjGhQsXDCcnJ+PAgQPmMdOmTTPatGljxMfH26lK2NLevXuNhg0bGomJieZ1GRkZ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1q3L0NBQNScKAFAhizUAgDvEM888k46Ojhw5ciRJMm/evBw4cCA//vhjvvzyywwODuajjz5KkmzYsCH79+/PwoULMzo6mtHR0Wzfvj1J8t577+XUqVP56quvcubMmbz88svp7OzMTz/9VNm5AQBUoVZKKVUPAQDAP2fLli25cuVK+vv7/3Lstddey5kzZ3Lu3Lm/HPvmm2+ydevWXLp0KcnMPdbef//9XLly5cZ76vV62tvbU6/X89BDD914/dlnn80TTzyR3bt3/+PnAwBwq/pX1QMAANA8pZTUarUkybfffpuenp5cuHAh165dy+TkZP7444/8/vvvWbBgwX/9/7Nnz2ZqaiorV6686fXx8fEsXrx41ucHALiVWKwBANxBzp8/nxUrVmRkZCRdXV155513smvXrtx77705efJk3nzzzUxMTPzPxdrY2FhaWloyPDyclpaWm47dfffdzTgFAIBbhsUaAMAdYnBwMGfPns0HH3yQ4eHhTE9Pp7e3N/Pmzdx29+uvv77p/fPnz8/U1NRNr61duzZTU1O5ePFinnrqqabNDgBwK7JYAwCYg8bHx/PLL79kamoqv/76awYGBtLT05Ourq50d3fnhx9+yPXr1/PZZ5/lxRdfzHfffZeDBw/e9BnLly/P2NhYjh8/no6OjixYsCArV67M66+/nu7u7vT29mbt2rX57bffcvz48axZsyYvvPBCRWcMANB8ngoKADAHDQwM5MEHH8zy5cvT2dmZEydO5MCBAzl69GhaWlrS0dGRffv2Ze/evVm1alUOHz6cnp6emz5jw4YN2bp1a1599dXcd999+fTTT5MkX3zxRbq7u/Phhx/msccey6ZNm3L69Ok88sgjVZwqAEBlPBUUAAAAABrgijUAAAAAaIDFGgAAAAA0wGINAAAAABpgsQYAAAAADbBYAwAAAIAGWKwBAAAAQAMs1gAAAACgARZrAAAAANAAizUAAAAAaIDFGgAAAAA0wGINAAAAABpgsQYAAAAADfg32I6FDeImamwAAAAASUVORK5CYII=",
            "text/plain": [
              "<Figure size 1500x600 with 1 Axes>"
            ]
          },
          "metadata": {},
          "output_type": "display_data"
        }
      ],
      "source": [
        "day_df = day_df.loc(axis=0)[:,:,'negative']\n",
        "\n",
        "#groupby and plot data\n",
        "ax2 = day_df.groupby(['tweet_created','airline']).sum().unstack().plot(kind = 'bar', color=['red', 'green', 'blue','yellow','purple','orange'], figsize = (15,6), rot = 70)\n",
        "labels = ['American','Delta','Southwest','US Airways','United','Virgin America']\n",
        "ax2.legend(labels = labels)\n",
        "ax2.set_xlabel('Date')\n",
        "ax2.set_ylabel('Negative Tweets')\n",
        "plt.show()"
      ]
    },
    {
      "cell_type": "markdown",
      "metadata": {
        "id": "E815CYR1cAMy"
      },
      "source": [
        "## **label encoding on airline_sentiment**"
      ]
    },
    {
      "cell_type": "code",
      "execution_count": 91,
      "metadata": {
        "colab": {
          "base_uri": "https://localhost:8080/",
          "height": 469
        },
        "id": "QmefSE6ub2Xo",
        "outputId": "bf1acf3e-57c7-4fae-b22a-c52df42cb50d"
      },
      "outputs": [
        {
          "data": {
            "text/html": [
              "<div>\n",
              "<style scoped>\n",
              "    .dataframe tbody tr th:only-of-type {\n",
              "        vertical-align: middle;\n",
              "    }\n",
              "\n",
              "    .dataframe tbody tr th {\n",
              "        vertical-align: top;\n",
              "    }\n",
              "\n",
              "    .dataframe thead th {\n",
              "        text-align: right;\n",
              "    }\n",
              "</style>\n",
              "<table border=\"1\" class=\"dataframe\">\n",
              "  <thead>\n",
              "    <tr style=\"text-align: right;\">\n",
              "      <th></th>\n",
              "      <th>tweet_id</th>\n",
              "      <th>airline_sentiment</th>\n",
              "      <th>airline_sentiment_confidence</th>\n",
              "      <th>negativereason</th>\n",
              "      <th>negativereason_confidence</th>\n",
              "      <th>airline</th>\n",
              "      <th>name</th>\n",
              "      <th>retweet_count</th>\n",
              "      <th>text</th>\n",
              "      <th>tweet_created</th>\n",
              "      <th>tweet_location</th>\n",
              "      <th>user_timezone</th>\n",
              "      <th>airline_sentiment_encoded</th>\n",
              "    </tr>\n",
              "  </thead>\n",
              "  <tbody>\n",
              "    <tr>\n",
              "      <th>0</th>\n",
              "      <td>570306133677760513</td>\n",
              "      <td>neutral</td>\n",
              "      <td>1.0000</td>\n",
              "      <td>NaN</td>\n",
              "      <td>NaN</td>\n",
              "      <td>Virgin America</td>\n",
              "      <td>cairdin</td>\n",
              "      <td>0</td>\n",
              "      <td>@VirginAmerica What @dhepburn said.</td>\n",
              "      <td>2015-02-24</td>\n",
              "      <td>NaN</td>\n",
              "      <td>Eastern Time (US &amp; Canada)</td>\n",
              "      <td>1</td>\n",
              "    </tr>\n",
              "    <tr>\n",
              "      <th>1</th>\n",
              "      <td>570301130888122368</td>\n",
              "      <td>positive</td>\n",
              "      <td>0.3486</td>\n",
              "      <td>NaN</td>\n",
              "      <td>0.0000</td>\n",
              "      <td>Virgin America</td>\n",
              "      <td>jnardino</td>\n",
              "      <td>0</td>\n",
              "      <td>@VirginAmerica plus you've added commercials t...</td>\n",
              "      <td>2015-02-24</td>\n",
              "      <td>NaN</td>\n",
              "      <td>Pacific Time (US &amp; Canada)</td>\n",
              "      <td>2</td>\n",
              "    </tr>\n",
              "    <tr>\n",
              "      <th>2</th>\n",
              "      <td>570301083672813571</td>\n",
              "      <td>neutral</td>\n",
              "      <td>0.6837</td>\n",
              "      <td>NaN</td>\n",
              "      <td>NaN</td>\n",
              "      <td>Virgin America</td>\n",
              "      <td>yvonnalynn</td>\n",
              "      <td>0</td>\n",
              "      <td>@VirginAmerica I didn't today... Must mean I n...</td>\n",
              "      <td>2015-02-24</td>\n",
              "      <td>Lets Play</td>\n",
              "      <td>Central Time (US &amp; Canada)</td>\n",
              "      <td>1</td>\n",
              "    </tr>\n",
              "    <tr>\n",
              "      <th>3</th>\n",
              "      <td>570301031407624196</td>\n",
              "      <td>negative</td>\n",
              "      <td>1.0000</td>\n",
              "      <td>Bad Flight</td>\n",
              "      <td>0.7033</td>\n",
              "      <td>Virgin America</td>\n",
              "      <td>jnardino</td>\n",
              "      <td>0</td>\n",
              "      <td>@VirginAmerica it's really aggressive to blast...</td>\n",
              "      <td>2015-02-24</td>\n",
              "      <td>NaN</td>\n",
              "      <td>Pacific Time (US &amp; Canada)</td>\n",
              "      <td>0</td>\n",
              "    </tr>\n",
              "    <tr>\n",
              "      <th>4</th>\n",
              "      <td>570300817074462722</td>\n",
              "      <td>negative</td>\n",
              "      <td>1.0000</td>\n",
              "      <td>Can't Tell</td>\n",
              "      <td>1.0000</td>\n",
              "      <td>Virgin America</td>\n",
              "      <td>jnardino</td>\n",
              "      <td>0</td>\n",
              "      <td>@VirginAmerica and it's a really big bad thing...</td>\n",
              "      <td>2015-02-24</td>\n",
              "      <td>NaN</td>\n",
              "      <td>Pacific Time (US &amp; Canada)</td>\n",
              "      <td>0</td>\n",
              "    </tr>\n",
              "  </tbody>\n",
              "</table>\n",
              "</div>"
            ],
            "text/plain": [
              "             tweet_id airline_sentiment  airline_sentiment_confidence  \\\n",
              "0  570306133677760513           neutral                        1.0000   \n",
              "1  570301130888122368          positive                        0.3486   \n",
              "2  570301083672813571           neutral                        0.6837   \n",
              "3  570301031407624196          negative                        1.0000   \n",
              "4  570300817074462722          negative                        1.0000   \n",
              "\n",
              "  negativereason  negativereason_confidence         airline        name  \\\n",
              "0            NaN                        NaN  Virgin America     cairdin   \n",
              "1            NaN                     0.0000  Virgin America    jnardino   \n",
              "2            NaN                        NaN  Virgin America  yvonnalynn   \n",
              "3     Bad Flight                     0.7033  Virgin America    jnardino   \n",
              "4     Can't Tell                     1.0000  Virgin America    jnardino   \n",
              "\n",
              "   retweet_count                                               text  \\\n",
              "0              0                @VirginAmerica What @dhepburn said.   \n",
              "1              0  @VirginAmerica plus you've added commercials t...   \n",
              "2              0  @VirginAmerica I didn't today... Must mean I n...   \n",
              "3              0  @VirginAmerica it's really aggressive to blast...   \n",
              "4              0  @VirginAmerica and it's a really big bad thing...   \n",
              "\n",
              "  tweet_created tweet_location               user_timezone  \\\n",
              "0    2015-02-24            NaN  Eastern Time (US & Canada)   \n",
              "1    2015-02-24            NaN  Pacific Time (US & Canada)   \n",
              "2    2015-02-24      Lets Play  Central Time (US & Canada)   \n",
              "3    2015-02-24            NaN  Pacific Time (US & Canada)   \n",
              "4    2015-02-24            NaN  Pacific Time (US & Canada)   \n",
              "\n",
              "   airline_sentiment_encoded  \n",
              "0                          1  \n",
              "1                          2  \n",
              "2                          1  \n",
              "3                          0  \n",
              "4                          0  "
            ]
          },
          "execution_count": 91,
          "metadata": {},
          "output_type": "execute_result"
        }
      ],
      "source": [
        "from sklearn.preprocessing import LabelEncoder\n",
        "\n",
        "le = LabelEncoder()\n",
        "le.fit(data['airline_sentiment'])\n",
        "\n",
        "data['airline_sentiment_encoded'] = le.transform(data['airline_sentiment'])\n",
        "data.head()"
      ]
    },
    {
      "cell_type": "markdown",
      "metadata": {
        "id": "bpzU8MOfQuOd"
      },
      "source": [
        "## **Preprocessing the tweet text data**"
      ]
    },
    {
      "cell_type": "markdown",
      "metadata": {
        "id": "SV8b0HkuQy7N"
      },
      "source": [
        "Now, we will clean the tweet text data and apply classification algorithms on it"
      ]
    },
    {
      "cell_type": "code",
      "execution_count": 92,
      "metadata": {
        "id": "9_Hw4yp_QNs2"
      },
      "outputs": [],
      "source": [
        "def tweet_to_words(tweet):\n",
        "    letters_only = re.sub(\"[^a-zA-Z]\", \" \",tweet)\n",
        "    words = letters_only.lower().split()\n",
        "    stops = set(stopwords.words(\"english\"))\n",
        "    meaningful_words = [w for w in words if not w in stops]\n",
        "    return( \" \".join( meaningful_words ))"
      ]
    },
    {
      "cell_type": "code",
      "execution_count": 93,
      "metadata": {
        "colab": {
          "base_uri": "https://localhost:8080/"
        },
        "id": "Be5lq5exQ2Eo",
        "outputId": "47dd7c70-818e-4b48-e2a0-9d5166acf447"
      },
      "outputs": [
        {
          "name": "stderr",
          "output_type": "stream",
          "text": [
            "[nltk_data] Downloading package stopwords to\n",
            "[nltk_data]     C:\\Users\\hp\\AppData\\Roaming\\nltk_data...\n",
            "[nltk_data]   Package stopwords is already up-to-date!\n"
          ]
        }
      ],
      "source": [
        "nltk.download('stopwords')\n",
        "data['clean_tweet']=data['text'].apply(lambda x: tweet_to_words(x))"
      ]
    },
    {
      "cell_type": "code",
      "execution_count": 94,
      "metadata": {
        "colab": {
          "base_uri": "https://localhost:8080/"
        },
        "id": "KdGF0ITj65BF",
        "outputId": "088fbd84-7e90-4d29-811a-b2370dc4fe1c"
      },
      "outputs": [
        {
          "data": {
            "text/plain": [
              "0                              virginamerica dhepburn said\n",
              "1        virginamerica plus added commercials experienc...\n",
              "2        virginamerica today must mean need take anothe...\n",
              "3        virginamerica really aggressive blast obnoxiou...\n",
              "4                       virginamerica really big bad thing\n",
              "                               ...                        \n",
              "14635       americanair thank got different flight chicago\n",
              "14636    americanair leaving minutes late flight warnin...\n",
              "14637    americanair please bring american airlines bla...\n",
              "14638    americanair money change flight answer phones ...\n",
              "14639    americanair ppl need know many seats next flig...\n",
              "Name: clean_tweet, Length: 14640, dtype: object"
            ]
          },
          "execution_count": 94,
          "metadata": {},
          "output_type": "execute_result"
        }
      ],
      "source": [
        "data['clean_tweet']"
      ]
    },
    {
      "cell_type": "markdown",
      "metadata": {
        "id": "xW8yjSQ1WwNS"
      },
      "source": [
        "# **Vectorization**"
      ]
    },
    {
      "cell_type": "code",
      "execution_count": 95,
      "metadata": {
        "colab": {
          "base_uri": "https://localhost:8080/"
        },
        "id": "BAbhoS5HWnJb",
        "outputId": "104c2a78-b4d6-413a-b0ad-2fcbfadcdb02"
      },
      "outputs": [
        {
          "name": "stdout",
          "output_type": "stream",
          "text": [
            "14640 14640\n"
          ]
        }
      ],
      "source": [
        "x = data.clean_tweet\n",
        "y = data.airline_sentiment\n",
        "\n",
        "print(len(x), len(y))"
      ]
    },
    {
      "cell_type": "code",
      "execution_count": 96,
      "metadata": {
        "colab": {
          "base_uri": "https://localhost:8080/"
        },
        "id": "DPQhqyFq65BG",
        "outputId": "c0a9611f-3995-4f43-e203-84973d4fd633"
      },
      "outputs": [
        {
          "data": {
            "text/plain": [
              "0                              virginamerica dhepburn said\n",
              "1        virginamerica plus added commercials experienc...\n",
              "2        virginamerica today must mean need take anothe...\n",
              "3        virginamerica really aggressive blast obnoxiou...\n",
              "4                       virginamerica really big bad thing\n",
              "                               ...                        \n",
              "14635       americanair thank got different flight chicago\n",
              "14636    americanair leaving minutes late flight warnin...\n",
              "14637    americanair please bring american airlines bla...\n",
              "14638    americanair money change flight answer phones ...\n",
              "14639    americanair ppl need know many seats next flig...\n",
              "Name: clean_tweet, Length: 14640, dtype: object"
            ]
          },
          "execution_count": 96,
          "metadata": {},
          "output_type": "execute_result"
        }
      ],
      "source": [
        "x"
      ]
    },
    {
      "cell_type": "code",
      "execution_count": 97,
      "metadata": {
        "colab": {
          "base_uri": "https://localhost:8080/"
        },
        "id": "eBYsPqFd65BG",
        "outputId": "f6f8a03c-457b-4e51-958e-ecfbeac90e56"
      },
      "outputs": [
        {
          "data": {
            "text/plain": [
              "0         neutral\n",
              "1        positive\n",
              "2         neutral\n",
              "3        negative\n",
              "4        negative\n",
              "           ...   \n",
              "14635    positive\n",
              "14636    negative\n",
              "14637     neutral\n",
              "14638    negative\n",
              "14639     neutral\n",
              "Name: airline_sentiment, Length: 14640, dtype: object"
            ]
          },
          "execution_count": 97,
          "metadata": {},
          "output_type": "execute_result"
        }
      ],
      "source": [
        "y"
      ]
    },
    {
      "cell_type": "markdown",
      "metadata": {
        "id": "HnxSANA1Ssof"
      },
      "source": [
        "### The data is split in the standard 80,20 ratio"
      ]
    },
    {
      "cell_type": "code",
      "execution_count": 98,
      "metadata": {
        "colab": {
          "base_uri": "https://localhost:8080/"
        },
        "id": "uzQrwwy7UEK_",
        "outputId": "ff9f3f2b-0bfe-4a0c-a95b-e24eb860bef9"
      },
      "outputs": [
        {
          "name": "stdout",
          "output_type": "stream",
          "text": [
            "10980 10980\n",
            "3660 3660\n"
          ]
        }
      ],
      "source": [
        "x_train, x_test, y_train, y_test = train_test_split(x, y, random_state=42)\n",
        "print(len(x_train), len(y_train))\n",
        "print(len(x_test), len(y_test))"
      ]
    },
    {
      "cell_type": "code",
      "execution_count": 99,
      "metadata": {
        "colab": {
          "base_uri": "https://localhost:8080/",
          "height": 75
        },
        "id": "-qzI5IbgQ7_q",
        "outputId": "9b6d65ca-9416-464a-8ce5-080165591067"
      },
      "outputs": [
        {
          "data": {
            "text/html": [
              "<style>#sk-container-id-3 {\n",
              "  /* Definition of color scheme common for light and dark mode */\n",
              "  --sklearn-color-text: #000;\n",
              "  --sklearn-color-text-muted: #666;\n",
              "  --sklearn-color-line: gray;\n",
              "  /* Definition of color scheme for unfitted estimators */\n",
              "  --sklearn-color-unfitted-level-0: #fff5e6;\n",
              "  --sklearn-color-unfitted-level-1: #f6e4d2;\n",
              "  --sklearn-color-unfitted-level-2: #ffe0b3;\n",
              "  --sklearn-color-unfitted-level-3: chocolate;\n",
              "  /* Definition of color scheme for fitted estimators */\n",
              "  --sklearn-color-fitted-level-0: #f0f8ff;\n",
              "  --sklearn-color-fitted-level-1: #d4ebff;\n",
              "  --sklearn-color-fitted-level-2: #b3dbfd;\n",
              "  --sklearn-color-fitted-level-3: cornflowerblue;\n",
              "\n",
              "  /* Specific color for light theme */\n",
              "  --sklearn-color-text-on-default-background: var(--sg-text-color, var(--theme-code-foreground, var(--jp-content-font-color1, black)));\n",
              "  --sklearn-color-background: var(--sg-background-color, var(--theme-background, var(--jp-layout-color0, white)));\n",
              "  --sklearn-color-border-box: var(--sg-text-color, var(--theme-code-foreground, var(--jp-content-font-color1, black)));\n",
              "  --sklearn-color-icon: #696969;\n",
              "\n",
              "  @media (prefers-color-scheme: dark) {\n",
              "    /* Redefinition of color scheme for dark theme */\n",
              "    --sklearn-color-text-on-default-background: var(--sg-text-color, var(--theme-code-foreground, var(--jp-content-font-color1, white)));\n",
              "    --sklearn-color-background: var(--sg-background-color, var(--theme-background, var(--jp-layout-color0, #111)));\n",
              "    --sklearn-color-border-box: var(--sg-text-color, var(--theme-code-foreground, var(--jp-content-font-color1, white)));\n",
              "    --sklearn-color-icon: #878787;\n",
              "  }\n",
              "}\n",
              "\n",
              "#sk-container-id-3 {\n",
              "  color: var(--sklearn-color-text);\n",
              "}\n",
              "\n",
              "#sk-container-id-3 pre {\n",
              "  padding: 0;\n",
              "}\n",
              "\n",
              "#sk-container-id-3 input.sk-hidden--visually {\n",
              "  border: 0;\n",
              "  clip: rect(1px 1px 1px 1px);\n",
              "  clip: rect(1px, 1px, 1px, 1px);\n",
              "  height: 1px;\n",
              "  margin: -1px;\n",
              "  overflow: hidden;\n",
              "  padding: 0;\n",
              "  position: absolute;\n",
              "  width: 1px;\n",
              "}\n",
              "\n",
              "#sk-container-id-3 div.sk-dashed-wrapped {\n",
              "  border: 1px dashed var(--sklearn-color-line);\n",
              "  margin: 0 0.4em 0.5em 0.4em;\n",
              "  box-sizing: border-box;\n",
              "  padding-bottom: 0.4em;\n",
              "  background-color: var(--sklearn-color-background);\n",
              "}\n",
              "\n",
              "#sk-container-id-3 div.sk-container {\n",
              "  /* jupyter's `normalize.less` sets `[hidden] { display: none; }`\n",
              "     but bootstrap.min.css set `[hidden] { display: none !important; }`\n",
              "     so we also need the `!important` here to be able to override the\n",
              "     default hidden behavior on the sphinx rendered scikit-learn.org.\n",
              "     See: https://github.com/scikit-learn/scikit-learn/issues/21755 */\n",
              "  display: inline-block !important;\n",
              "  position: relative;\n",
              "}\n",
              "\n",
              "#sk-container-id-3 div.sk-text-repr-fallback {\n",
              "  display: none;\n",
              "}\n",
              "\n",
              "div.sk-parallel-item,\n",
              "div.sk-serial,\n",
              "div.sk-item {\n",
              "  /* draw centered vertical line to link estimators */\n",
              "  background-image: linear-gradient(var(--sklearn-color-text-on-default-background), var(--sklearn-color-text-on-default-background));\n",
              "  background-size: 2px 100%;\n",
              "  background-repeat: no-repeat;\n",
              "  background-position: center center;\n",
              "}\n",
              "\n",
              "/* Parallel-specific style estimator block */\n",
              "\n",
              "#sk-container-id-3 div.sk-parallel-item::after {\n",
              "  content: \"\";\n",
              "  width: 100%;\n",
              "  border-bottom: 2px solid var(--sklearn-color-text-on-default-background);\n",
              "  flex-grow: 1;\n",
              "}\n",
              "\n",
              "#sk-container-id-3 div.sk-parallel {\n",
              "  display: flex;\n",
              "  align-items: stretch;\n",
              "  justify-content: center;\n",
              "  background-color: var(--sklearn-color-background);\n",
              "  position: relative;\n",
              "}\n",
              "\n",
              "#sk-container-id-3 div.sk-parallel-item {\n",
              "  display: flex;\n",
              "  flex-direction: column;\n",
              "}\n",
              "\n",
              "#sk-container-id-3 div.sk-parallel-item:first-child::after {\n",
              "  align-self: flex-end;\n",
              "  width: 50%;\n",
              "}\n",
              "\n",
              "#sk-container-id-3 div.sk-parallel-item:last-child::after {\n",
              "  align-self: flex-start;\n",
              "  width: 50%;\n",
              "}\n",
              "\n",
              "#sk-container-id-3 div.sk-parallel-item:only-child::after {\n",
              "  width: 0;\n",
              "}\n",
              "\n",
              "/* Serial-specific style estimator block */\n",
              "\n",
              "#sk-container-id-3 div.sk-serial {\n",
              "  display: flex;\n",
              "  flex-direction: column;\n",
              "  align-items: center;\n",
              "  background-color: var(--sklearn-color-background);\n",
              "  padding-right: 1em;\n",
              "  padding-left: 1em;\n",
              "}\n",
              "\n",
              "\n",
              "/* Toggleable style: style used for estimator/Pipeline/ColumnTransformer box that is\n",
              "clickable and can be expanded/collapsed.\n",
              "- Pipeline and ColumnTransformer use this feature and define the default style\n",
              "- Estimators will overwrite some part of the style using the `sk-estimator` class\n",
              "*/\n",
              "\n",
              "/* Pipeline and ColumnTransformer style (default) */\n",
              "\n",
              "#sk-container-id-3 div.sk-toggleable {\n",
              "  /* Default theme specific background. It is overwritten whether we have a\n",
              "  specific estimator or a Pipeline/ColumnTransformer */\n",
              "  background-color: var(--sklearn-color-background);\n",
              "}\n",
              "\n",
              "/* Toggleable label */\n",
              "#sk-container-id-3 label.sk-toggleable__label {\n",
              "  cursor: pointer;\n",
              "  display: flex;\n",
              "  width: 100%;\n",
              "  margin-bottom: 0;\n",
              "  padding: 0.5em;\n",
              "  box-sizing: border-box;\n",
              "  text-align: center;\n",
              "  align-items: start;\n",
              "  justify-content: space-between;\n",
              "  gap: 0.5em;\n",
              "}\n",
              "\n",
              "#sk-container-id-3 label.sk-toggleable__label .caption {\n",
              "  font-size: 0.6rem;\n",
              "  font-weight: lighter;\n",
              "  color: var(--sklearn-color-text-muted);\n",
              "}\n",
              "\n",
              "#sk-container-id-3 label.sk-toggleable__label-arrow:before {\n",
              "  /* Arrow on the left of the label */\n",
              "  content: \"▸\";\n",
              "  float: left;\n",
              "  margin-right: 0.25em;\n",
              "  color: var(--sklearn-color-icon);\n",
              "}\n",
              "\n",
              "#sk-container-id-3 label.sk-toggleable__label-arrow:hover:before {\n",
              "  color: var(--sklearn-color-text);\n",
              "}\n",
              "\n",
              "/* Toggleable content - dropdown */\n",
              "\n",
              "#sk-container-id-3 div.sk-toggleable__content {\n",
              "  max-height: 0;\n",
              "  max-width: 0;\n",
              "  overflow: hidden;\n",
              "  text-align: left;\n",
              "  /* unfitted */\n",
              "  background-color: var(--sklearn-color-unfitted-level-0);\n",
              "}\n",
              "\n",
              "#sk-container-id-3 div.sk-toggleable__content.fitted {\n",
              "  /* fitted */\n",
              "  background-color: var(--sklearn-color-fitted-level-0);\n",
              "}\n",
              "\n",
              "#sk-container-id-3 div.sk-toggleable__content pre {\n",
              "  margin: 0.2em;\n",
              "  border-radius: 0.25em;\n",
              "  color: var(--sklearn-color-text);\n",
              "  /* unfitted */\n",
              "  background-color: var(--sklearn-color-unfitted-level-0);\n",
              "}\n",
              "\n",
              "#sk-container-id-3 div.sk-toggleable__content.fitted pre {\n",
              "  /* unfitted */\n",
              "  background-color: var(--sklearn-color-fitted-level-0);\n",
              "}\n",
              "\n",
              "#sk-container-id-3 input.sk-toggleable__control:checked~div.sk-toggleable__content {\n",
              "  /* Expand drop-down */\n",
              "  max-height: 200px;\n",
              "  max-width: 100%;\n",
              "  overflow: auto;\n",
              "}\n",
              "\n",
              "#sk-container-id-3 input.sk-toggleable__control:checked~label.sk-toggleable__label-arrow:before {\n",
              "  content: \"▾\";\n",
              "}\n",
              "\n",
              "/* Pipeline/ColumnTransformer-specific style */\n",
              "\n",
              "#sk-container-id-3 div.sk-label input.sk-toggleable__control:checked~label.sk-toggleable__label {\n",
              "  color: var(--sklearn-color-text);\n",
              "  background-color: var(--sklearn-color-unfitted-level-2);\n",
              "}\n",
              "\n",
              "#sk-container-id-3 div.sk-label.fitted input.sk-toggleable__control:checked~label.sk-toggleable__label {\n",
              "  background-color: var(--sklearn-color-fitted-level-2);\n",
              "}\n",
              "\n",
              "/* Estimator-specific style */\n",
              "\n",
              "/* Colorize estimator box */\n",
              "#sk-container-id-3 div.sk-estimator input.sk-toggleable__control:checked~label.sk-toggleable__label {\n",
              "  /* unfitted */\n",
              "  background-color: var(--sklearn-color-unfitted-level-2);\n",
              "}\n",
              "\n",
              "#sk-container-id-3 div.sk-estimator.fitted input.sk-toggleable__control:checked~label.sk-toggleable__label {\n",
              "  /* fitted */\n",
              "  background-color: var(--sklearn-color-fitted-level-2);\n",
              "}\n",
              "\n",
              "#sk-container-id-3 div.sk-label label.sk-toggleable__label,\n",
              "#sk-container-id-3 div.sk-label label {\n",
              "  /* The background is the default theme color */\n",
              "  color: var(--sklearn-color-text-on-default-background);\n",
              "}\n",
              "\n",
              "/* On hover, darken the color of the background */\n",
              "#sk-container-id-3 div.sk-label:hover label.sk-toggleable__label {\n",
              "  color: var(--sklearn-color-text);\n",
              "  background-color: var(--sklearn-color-unfitted-level-2);\n",
              "}\n",
              "\n",
              "/* Label box, darken color on hover, fitted */\n",
              "#sk-container-id-3 div.sk-label.fitted:hover label.sk-toggleable__label.fitted {\n",
              "  color: var(--sklearn-color-text);\n",
              "  background-color: var(--sklearn-color-fitted-level-2);\n",
              "}\n",
              "\n",
              "/* Estimator label */\n",
              "\n",
              "#sk-container-id-3 div.sk-label label {\n",
              "  font-family: monospace;\n",
              "  font-weight: bold;\n",
              "  display: inline-block;\n",
              "  line-height: 1.2em;\n",
              "}\n",
              "\n",
              "#sk-container-id-3 div.sk-label-container {\n",
              "  text-align: center;\n",
              "}\n",
              "\n",
              "/* Estimator-specific */\n",
              "#sk-container-id-3 div.sk-estimator {\n",
              "  font-family: monospace;\n",
              "  border: 1px dotted var(--sklearn-color-border-box);\n",
              "  border-radius: 0.25em;\n",
              "  box-sizing: border-box;\n",
              "  margin-bottom: 0.5em;\n",
              "  /* unfitted */\n",
              "  background-color: var(--sklearn-color-unfitted-level-0);\n",
              "}\n",
              "\n",
              "#sk-container-id-3 div.sk-estimator.fitted {\n",
              "  /* fitted */\n",
              "  background-color: var(--sklearn-color-fitted-level-0);\n",
              "}\n",
              "\n",
              "/* on hover */\n",
              "#sk-container-id-3 div.sk-estimator:hover {\n",
              "  /* unfitted */\n",
              "  background-color: var(--sklearn-color-unfitted-level-2);\n",
              "}\n",
              "\n",
              "#sk-container-id-3 div.sk-estimator.fitted:hover {\n",
              "  /* fitted */\n",
              "  background-color: var(--sklearn-color-fitted-level-2);\n",
              "}\n",
              "\n",
              "/* Specification for estimator info (e.g. \"i\" and \"?\") */\n",
              "\n",
              "/* Common style for \"i\" and \"?\" */\n",
              "\n",
              ".sk-estimator-doc-link,\n",
              "a:link.sk-estimator-doc-link,\n",
              "a:visited.sk-estimator-doc-link {\n",
              "  float: right;\n",
              "  font-size: smaller;\n",
              "  line-height: 1em;\n",
              "  font-family: monospace;\n",
              "  background-color: var(--sklearn-color-background);\n",
              "  border-radius: 1em;\n",
              "  height: 1em;\n",
              "  width: 1em;\n",
              "  text-decoration: none !important;\n",
              "  margin-left: 0.5em;\n",
              "  text-align: center;\n",
              "  /* unfitted */\n",
              "  border: var(--sklearn-color-unfitted-level-1) 1pt solid;\n",
              "  color: var(--sklearn-color-unfitted-level-1);\n",
              "}\n",
              "\n",
              ".sk-estimator-doc-link.fitted,\n",
              "a:link.sk-estimator-doc-link.fitted,\n",
              "a:visited.sk-estimator-doc-link.fitted {\n",
              "  /* fitted */\n",
              "  border: var(--sklearn-color-fitted-level-1) 1pt solid;\n",
              "  color: var(--sklearn-color-fitted-level-1);\n",
              "}\n",
              "\n",
              "/* On hover */\n",
              "div.sk-estimator:hover .sk-estimator-doc-link:hover,\n",
              ".sk-estimator-doc-link:hover,\n",
              "div.sk-label-container:hover .sk-estimator-doc-link:hover,\n",
              ".sk-estimator-doc-link:hover {\n",
              "  /* unfitted */\n",
              "  background-color: var(--sklearn-color-unfitted-level-3);\n",
              "  color: var(--sklearn-color-background);\n",
              "  text-decoration: none;\n",
              "}\n",
              "\n",
              "div.sk-estimator.fitted:hover .sk-estimator-doc-link.fitted:hover,\n",
              ".sk-estimator-doc-link.fitted:hover,\n",
              "div.sk-label-container:hover .sk-estimator-doc-link.fitted:hover,\n",
              ".sk-estimator-doc-link.fitted:hover {\n",
              "  /* fitted */\n",
              "  background-color: var(--sklearn-color-fitted-level-3);\n",
              "  color: var(--sklearn-color-background);\n",
              "  text-decoration: none;\n",
              "}\n",
              "\n",
              "/* Span, style for the box shown on hovering the info icon */\n",
              ".sk-estimator-doc-link span {\n",
              "  display: none;\n",
              "  z-index: 9999;\n",
              "  position: relative;\n",
              "  font-weight: normal;\n",
              "  right: .2ex;\n",
              "  padding: .5ex;\n",
              "  margin: .5ex;\n",
              "  width: min-content;\n",
              "  min-width: 20ex;\n",
              "  max-width: 50ex;\n",
              "  color: var(--sklearn-color-text);\n",
              "  box-shadow: 2pt 2pt 4pt #999;\n",
              "  /* unfitted */\n",
              "  background: var(--sklearn-color-unfitted-level-0);\n",
              "  border: .5pt solid var(--sklearn-color-unfitted-level-3);\n",
              "}\n",
              "\n",
              ".sk-estimator-doc-link.fitted span {\n",
              "  /* fitted */\n",
              "  background: var(--sklearn-color-fitted-level-0);\n",
              "  border: var(--sklearn-color-fitted-level-3);\n",
              "}\n",
              "\n",
              ".sk-estimator-doc-link:hover span {\n",
              "  display: block;\n",
              "}\n",
              "\n",
              "/* \"?\"-specific style due to the `<a>` HTML tag */\n",
              "\n",
              "#sk-container-id-3 a.estimator_doc_link {\n",
              "  float: right;\n",
              "  font-size: 1rem;\n",
              "  line-height: 1em;\n",
              "  font-family: monospace;\n",
              "  background-color: var(--sklearn-color-background);\n",
              "  border-radius: 1rem;\n",
              "  height: 1rem;\n",
              "  width: 1rem;\n",
              "  text-decoration: none;\n",
              "  /* unfitted */\n",
              "  color: var(--sklearn-color-unfitted-level-1);\n",
              "  border: var(--sklearn-color-unfitted-level-1) 1pt solid;\n",
              "}\n",
              "\n",
              "#sk-container-id-3 a.estimator_doc_link.fitted {\n",
              "  /* fitted */\n",
              "  border: var(--sklearn-color-fitted-level-1) 1pt solid;\n",
              "  color: var(--sklearn-color-fitted-level-1);\n",
              "}\n",
              "\n",
              "/* On hover */\n",
              "#sk-container-id-3 a.estimator_doc_link:hover {\n",
              "  /* unfitted */\n",
              "  background-color: var(--sklearn-color-unfitted-level-3);\n",
              "  color: var(--sklearn-color-background);\n",
              "  text-decoration: none;\n",
              "}\n",
              "\n",
              "#sk-container-id-3 a.estimator_doc_link.fitted:hover {\n",
              "  /* fitted */\n",
              "  background-color: var(--sklearn-color-fitted-level-3);\n",
              "}\n",
              "</style><div id=\"sk-container-id-3\" class=\"sk-top-container\"><div class=\"sk-text-repr-fallback\"><pre>CountVectorizer()</pre><b>In a Jupyter environment, please rerun this cell to show the HTML representation or trust the notebook. <br />On GitHub, the HTML representation is unable to render, please try loading this page with nbviewer.org.</b></div><div class=\"sk-container\" hidden><div class=\"sk-item\"><div class=\"sk-estimator fitted sk-toggleable\"><input class=\"sk-toggleable__control sk-hidden--visually\" id=\"sk-estimator-id-3\" type=\"checkbox\" checked><label for=\"sk-estimator-id-3\" class=\"sk-toggleable__label fitted sk-toggleable__label-arrow\"><div><div>CountVectorizer</div></div><div><a class=\"sk-estimator-doc-link fitted\" rel=\"noreferrer\" target=\"_blank\" href=\"https://scikit-learn.org/1.6/modules/generated/sklearn.feature_extraction.text.CountVectorizer.html\">?<span>Documentation for CountVectorizer</span></a><span class=\"sk-estimator-doc-link fitted\">i<span>Fitted</span></span></div></label><div class=\"sk-toggleable__content fitted\"><pre>CountVectorizer()</pre></div> </div></div></div></div>"
            ],
            "text/plain": [
              "CountVectorizer()"
            ]
          },
          "execution_count": 99,
          "metadata": {},
          "output_type": "execute_result"
        }
      ],
      "source": [
        "from sklearn.feature_extraction.text import CountVectorizer\n",
        "\n",
        "# instantiate the vectorizer\n",
        "vect = CountVectorizer()\n",
        "vect.fit(x_train)"
      ]
    },
    {
      "cell_type": "code",
      "execution_count": 100,
      "metadata": {
        "id": "de2ezWTtUujF"
      },
      "outputs": [],
      "source": [
        "# Use the trained to create a document-term matrix from train and test sets\n",
        "x_train_dtm = vect.transform(x_train)\n",
        "x_test_dtm = vect.transform(x_test)"
      ]
    },
    {
      "cell_type": "code",
      "execution_count": 101,
      "metadata": {
        "colab": {
          "base_uri": "https://localhost:8080/",
          "height": 92
        },
        "id": "bJdBrQBJUufk",
        "outputId": "287ce189-5c03-409e-b158-8066de48677a"
      },
      "outputs": [
        {
          "data": {
            "text/html": [
              "<style>#sk-container-id-4 {\n",
              "  /* Definition of color scheme common for light and dark mode */\n",
              "  --sklearn-color-text: #000;\n",
              "  --sklearn-color-text-muted: #666;\n",
              "  --sklearn-color-line: gray;\n",
              "  /* Definition of color scheme for unfitted estimators */\n",
              "  --sklearn-color-unfitted-level-0: #fff5e6;\n",
              "  --sklearn-color-unfitted-level-1: #f6e4d2;\n",
              "  --sklearn-color-unfitted-level-2: #ffe0b3;\n",
              "  --sklearn-color-unfitted-level-3: chocolate;\n",
              "  /* Definition of color scheme for fitted estimators */\n",
              "  --sklearn-color-fitted-level-0: #f0f8ff;\n",
              "  --sklearn-color-fitted-level-1: #d4ebff;\n",
              "  --sklearn-color-fitted-level-2: #b3dbfd;\n",
              "  --sklearn-color-fitted-level-3: cornflowerblue;\n",
              "\n",
              "  /* Specific color for light theme */\n",
              "  --sklearn-color-text-on-default-background: var(--sg-text-color, var(--theme-code-foreground, var(--jp-content-font-color1, black)));\n",
              "  --sklearn-color-background: var(--sg-background-color, var(--theme-background, var(--jp-layout-color0, white)));\n",
              "  --sklearn-color-border-box: var(--sg-text-color, var(--theme-code-foreground, var(--jp-content-font-color1, black)));\n",
              "  --sklearn-color-icon: #696969;\n",
              "\n",
              "  @media (prefers-color-scheme: dark) {\n",
              "    /* Redefinition of color scheme for dark theme */\n",
              "    --sklearn-color-text-on-default-background: var(--sg-text-color, var(--theme-code-foreground, var(--jp-content-font-color1, white)));\n",
              "    --sklearn-color-background: var(--sg-background-color, var(--theme-background, var(--jp-layout-color0, #111)));\n",
              "    --sklearn-color-border-box: var(--sg-text-color, var(--theme-code-foreground, var(--jp-content-font-color1, white)));\n",
              "    --sklearn-color-icon: #878787;\n",
              "  }\n",
              "}\n",
              "\n",
              "#sk-container-id-4 {\n",
              "  color: var(--sklearn-color-text);\n",
              "}\n",
              "\n",
              "#sk-container-id-4 pre {\n",
              "  padding: 0;\n",
              "}\n",
              "\n",
              "#sk-container-id-4 input.sk-hidden--visually {\n",
              "  border: 0;\n",
              "  clip: rect(1px 1px 1px 1px);\n",
              "  clip: rect(1px, 1px, 1px, 1px);\n",
              "  height: 1px;\n",
              "  margin: -1px;\n",
              "  overflow: hidden;\n",
              "  padding: 0;\n",
              "  position: absolute;\n",
              "  width: 1px;\n",
              "}\n",
              "\n",
              "#sk-container-id-4 div.sk-dashed-wrapped {\n",
              "  border: 1px dashed var(--sklearn-color-line);\n",
              "  margin: 0 0.4em 0.5em 0.4em;\n",
              "  box-sizing: border-box;\n",
              "  padding-bottom: 0.4em;\n",
              "  background-color: var(--sklearn-color-background);\n",
              "}\n",
              "\n",
              "#sk-container-id-4 div.sk-container {\n",
              "  /* jupyter's `normalize.less` sets `[hidden] { display: none; }`\n",
              "     but bootstrap.min.css set `[hidden] { display: none !important; }`\n",
              "     so we also need the `!important` here to be able to override the\n",
              "     default hidden behavior on the sphinx rendered scikit-learn.org.\n",
              "     See: https://github.com/scikit-learn/scikit-learn/issues/21755 */\n",
              "  display: inline-block !important;\n",
              "  position: relative;\n",
              "}\n",
              "\n",
              "#sk-container-id-4 div.sk-text-repr-fallback {\n",
              "  display: none;\n",
              "}\n",
              "\n",
              "div.sk-parallel-item,\n",
              "div.sk-serial,\n",
              "div.sk-item {\n",
              "  /* draw centered vertical line to link estimators */\n",
              "  background-image: linear-gradient(var(--sklearn-color-text-on-default-background), var(--sklearn-color-text-on-default-background));\n",
              "  background-size: 2px 100%;\n",
              "  background-repeat: no-repeat;\n",
              "  background-position: center center;\n",
              "}\n",
              "\n",
              "/* Parallel-specific style estimator block */\n",
              "\n",
              "#sk-container-id-4 div.sk-parallel-item::after {\n",
              "  content: \"\";\n",
              "  width: 100%;\n",
              "  border-bottom: 2px solid var(--sklearn-color-text-on-default-background);\n",
              "  flex-grow: 1;\n",
              "}\n",
              "\n",
              "#sk-container-id-4 div.sk-parallel {\n",
              "  display: flex;\n",
              "  align-items: stretch;\n",
              "  justify-content: center;\n",
              "  background-color: var(--sklearn-color-background);\n",
              "  position: relative;\n",
              "}\n",
              "\n",
              "#sk-container-id-4 div.sk-parallel-item {\n",
              "  display: flex;\n",
              "  flex-direction: column;\n",
              "}\n",
              "\n",
              "#sk-container-id-4 div.sk-parallel-item:first-child::after {\n",
              "  align-self: flex-end;\n",
              "  width: 50%;\n",
              "}\n",
              "\n",
              "#sk-container-id-4 div.sk-parallel-item:last-child::after {\n",
              "  align-self: flex-start;\n",
              "  width: 50%;\n",
              "}\n",
              "\n",
              "#sk-container-id-4 div.sk-parallel-item:only-child::after {\n",
              "  width: 0;\n",
              "}\n",
              "\n",
              "/* Serial-specific style estimator block */\n",
              "\n",
              "#sk-container-id-4 div.sk-serial {\n",
              "  display: flex;\n",
              "  flex-direction: column;\n",
              "  align-items: center;\n",
              "  background-color: var(--sklearn-color-background);\n",
              "  padding-right: 1em;\n",
              "  padding-left: 1em;\n",
              "}\n",
              "\n",
              "\n",
              "/* Toggleable style: style used for estimator/Pipeline/ColumnTransformer box that is\n",
              "clickable and can be expanded/collapsed.\n",
              "- Pipeline and ColumnTransformer use this feature and define the default style\n",
              "- Estimators will overwrite some part of the style using the `sk-estimator` class\n",
              "*/\n",
              "\n",
              "/* Pipeline and ColumnTransformer style (default) */\n",
              "\n",
              "#sk-container-id-4 div.sk-toggleable {\n",
              "  /* Default theme specific background. It is overwritten whether we have a\n",
              "  specific estimator or a Pipeline/ColumnTransformer */\n",
              "  background-color: var(--sklearn-color-background);\n",
              "}\n",
              "\n",
              "/* Toggleable label */\n",
              "#sk-container-id-4 label.sk-toggleable__label {\n",
              "  cursor: pointer;\n",
              "  display: flex;\n",
              "  width: 100%;\n",
              "  margin-bottom: 0;\n",
              "  padding: 0.5em;\n",
              "  box-sizing: border-box;\n",
              "  text-align: center;\n",
              "  align-items: start;\n",
              "  justify-content: space-between;\n",
              "  gap: 0.5em;\n",
              "}\n",
              "\n",
              "#sk-container-id-4 label.sk-toggleable__label .caption {\n",
              "  font-size: 0.6rem;\n",
              "  font-weight: lighter;\n",
              "  color: var(--sklearn-color-text-muted);\n",
              "}\n",
              "\n",
              "#sk-container-id-4 label.sk-toggleable__label-arrow:before {\n",
              "  /* Arrow on the left of the label */\n",
              "  content: \"▸\";\n",
              "  float: left;\n",
              "  margin-right: 0.25em;\n",
              "  color: var(--sklearn-color-icon);\n",
              "}\n",
              "\n",
              "#sk-container-id-4 label.sk-toggleable__label-arrow:hover:before {\n",
              "  color: var(--sklearn-color-text);\n",
              "}\n",
              "\n",
              "/* Toggleable content - dropdown */\n",
              "\n",
              "#sk-container-id-4 div.sk-toggleable__content {\n",
              "  max-height: 0;\n",
              "  max-width: 0;\n",
              "  overflow: hidden;\n",
              "  text-align: left;\n",
              "  /* unfitted */\n",
              "  background-color: var(--sklearn-color-unfitted-level-0);\n",
              "}\n",
              "\n",
              "#sk-container-id-4 div.sk-toggleable__content.fitted {\n",
              "  /* fitted */\n",
              "  background-color: var(--sklearn-color-fitted-level-0);\n",
              "}\n",
              "\n",
              "#sk-container-id-4 div.sk-toggleable__content pre {\n",
              "  margin: 0.2em;\n",
              "  border-radius: 0.25em;\n",
              "  color: var(--sklearn-color-text);\n",
              "  /* unfitted */\n",
              "  background-color: var(--sklearn-color-unfitted-level-0);\n",
              "}\n",
              "\n",
              "#sk-container-id-4 div.sk-toggleable__content.fitted pre {\n",
              "  /* unfitted */\n",
              "  background-color: var(--sklearn-color-fitted-level-0);\n",
              "}\n",
              "\n",
              "#sk-container-id-4 input.sk-toggleable__control:checked~div.sk-toggleable__content {\n",
              "  /* Expand drop-down */\n",
              "  max-height: 200px;\n",
              "  max-width: 100%;\n",
              "  overflow: auto;\n",
              "}\n",
              "\n",
              "#sk-container-id-4 input.sk-toggleable__control:checked~label.sk-toggleable__label-arrow:before {\n",
              "  content: \"▾\";\n",
              "}\n",
              "\n",
              "/* Pipeline/ColumnTransformer-specific style */\n",
              "\n",
              "#sk-container-id-4 div.sk-label input.sk-toggleable__control:checked~label.sk-toggleable__label {\n",
              "  color: var(--sklearn-color-text);\n",
              "  background-color: var(--sklearn-color-unfitted-level-2);\n",
              "}\n",
              "\n",
              "#sk-container-id-4 div.sk-label.fitted input.sk-toggleable__control:checked~label.sk-toggleable__label {\n",
              "  background-color: var(--sklearn-color-fitted-level-2);\n",
              "}\n",
              "\n",
              "/* Estimator-specific style */\n",
              "\n",
              "/* Colorize estimator box */\n",
              "#sk-container-id-4 div.sk-estimator input.sk-toggleable__control:checked~label.sk-toggleable__label {\n",
              "  /* unfitted */\n",
              "  background-color: var(--sklearn-color-unfitted-level-2);\n",
              "}\n",
              "\n",
              "#sk-container-id-4 div.sk-estimator.fitted input.sk-toggleable__control:checked~label.sk-toggleable__label {\n",
              "  /* fitted */\n",
              "  background-color: var(--sklearn-color-fitted-level-2);\n",
              "}\n",
              "\n",
              "#sk-container-id-4 div.sk-label label.sk-toggleable__label,\n",
              "#sk-container-id-4 div.sk-label label {\n",
              "  /* The background is the default theme color */\n",
              "  color: var(--sklearn-color-text-on-default-background);\n",
              "}\n",
              "\n",
              "/* On hover, darken the color of the background */\n",
              "#sk-container-id-4 div.sk-label:hover label.sk-toggleable__label {\n",
              "  color: var(--sklearn-color-text);\n",
              "  background-color: var(--sklearn-color-unfitted-level-2);\n",
              "}\n",
              "\n",
              "/* Label box, darken color on hover, fitted */\n",
              "#sk-container-id-4 div.sk-label.fitted:hover label.sk-toggleable__label.fitted {\n",
              "  color: var(--sklearn-color-text);\n",
              "  background-color: var(--sklearn-color-fitted-level-2);\n",
              "}\n",
              "\n",
              "/* Estimator label */\n",
              "\n",
              "#sk-container-id-4 div.sk-label label {\n",
              "  font-family: monospace;\n",
              "  font-weight: bold;\n",
              "  display: inline-block;\n",
              "  line-height: 1.2em;\n",
              "}\n",
              "\n",
              "#sk-container-id-4 div.sk-label-container {\n",
              "  text-align: center;\n",
              "}\n",
              "\n",
              "/* Estimator-specific */\n",
              "#sk-container-id-4 div.sk-estimator {\n",
              "  font-family: monospace;\n",
              "  border: 1px dotted var(--sklearn-color-border-box);\n",
              "  border-radius: 0.25em;\n",
              "  box-sizing: border-box;\n",
              "  margin-bottom: 0.5em;\n",
              "  /* unfitted */\n",
              "  background-color: var(--sklearn-color-unfitted-level-0);\n",
              "}\n",
              "\n",
              "#sk-container-id-4 div.sk-estimator.fitted {\n",
              "  /* fitted */\n",
              "  background-color: var(--sklearn-color-fitted-level-0);\n",
              "}\n",
              "\n",
              "/* on hover */\n",
              "#sk-container-id-4 div.sk-estimator:hover {\n",
              "  /* unfitted */\n",
              "  background-color: var(--sklearn-color-unfitted-level-2);\n",
              "}\n",
              "\n",
              "#sk-container-id-4 div.sk-estimator.fitted:hover {\n",
              "  /* fitted */\n",
              "  background-color: var(--sklearn-color-fitted-level-2);\n",
              "}\n",
              "\n",
              "/* Specification for estimator info (e.g. \"i\" and \"?\") */\n",
              "\n",
              "/* Common style for \"i\" and \"?\" */\n",
              "\n",
              ".sk-estimator-doc-link,\n",
              "a:link.sk-estimator-doc-link,\n",
              "a:visited.sk-estimator-doc-link {\n",
              "  float: right;\n",
              "  font-size: smaller;\n",
              "  line-height: 1em;\n",
              "  font-family: monospace;\n",
              "  background-color: var(--sklearn-color-background);\n",
              "  border-radius: 1em;\n",
              "  height: 1em;\n",
              "  width: 1em;\n",
              "  text-decoration: none !important;\n",
              "  margin-left: 0.5em;\n",
              "  text-align: center;\n",
              "  /* unfitted */\n",
              "  border: var(--sklearn-color-unfitted-level-1) 1pt solid;\n",
              "  color: var(--sklearn-color-unfitted-level-1);\n",
              "}\n",
              "\n",
              ".sk-estimator-doc-link.fitted,\n",
              "a:link.sk-estimator-doc-link.fitted,\n",
              "a:visited.sk-estimator-doc-link.fitted {\n",
              "  /* fitted */\n",
              "  border: var(--sklearn-color-fitted-level-1) 1pt solid;\n",
              "  color: var(--sklearn-color-fitted-level-1);\n",
              "}\n",
              "\n",
              "/* On hover */\n",
              "div.sk-estimator:hover .sk-estimator-doc-link:hover,\n",
              ".sk-estimator-doc-link:hover,\n",
              "div.sk-label-container:hover .sk-estimator-doc-link:hover,\n",
              ".sk-estimator-doc-link:hover {\n",
              "  /* unfitted */\n",
              "  background-color: var(--sklearn-color-unfitted-level-3);\n",
              "  color: var(--sklearn-color-background);\n",
              "  text-decoration: none;\n",
              "}\n",
              "\n",
              "div.sk-estimator.fitted:hover .sk-estimator-doc-link.fitted:hover,\n",
              ".sk-estimator-doc-link.fitted:hover,\n",
              "div.sk-label-container:hover .sk-estimator-doc-link.fitted:hover,\n",
              ".sk-estimator-doc-link.fitted:hover {\n",
              "  /* fitted */\n",
              "  background-color: var(--sklearn-color-fitted-level-3);\n",
              "  color: var(--sklearn-color-background);\n",
              "  text-decoration: none;\n",
              "}\n",
              "\n",
              "/* Span, style for the box shown on hovering the info icon */\n",
              ".sk-estimator-doc-link span {\n",
              "  display: none;\n",
              "  z-index: 9999;\n",
              "  position: relative;\n",
              "  font-weight: normal;\n",
              "  right: .2ex;\n",
              "  padding: .5ex;\n",
              "  margin: .5ex;\n",
              "  width: min-content;\n",
              "  min-width: 20ex;\n",
              "  max-width: 50ex;\n",
              "  color: var(--sklearn-color-text);\n",
              "  box-shadow: 2pt 2pt 4pt #999;\n",
              "  /* unfitted */\n",
              "  background: var(--sklearn-color-unfitted-level-0);\n",
              "  border: .5pt solid var(--sklearn-color-unfitted-level-3);\n",
              "}\n",
              "\n",
              ".sk-estimator-doc-link.fitted span {\n",
              "  /* fitted */\n",
              "  background: var(--sklearn-color-fitted-level-0);\n",
              "  border: var(--sklearn-color-fitted-level-3);\n",
              "}\n",
              "\n",
              ".sk-estimator-doc-link:hover span {\n",
              "  display: block;\n",
              "}\n",
              "\n",
              "/* \"?\"-specific style due to the `<a>` HTML tag */\n",
              "\n",
              "#sk-container-id-4 a.estimator_doc_link {\n",
              "  float: right;\n",
              "  font-size: 1rem;\n",
              "  line-height: 1em;\n",
              "  font-family: monospace;\n",
              "  background-color: var(--sklearn-color-background);\n",
              "  border-radius: 1rem;\n",
              "  height: 1rem;\n",
              "  width: 1rem;\n",
              "  text-decoration: none;\n",
              "  /* unfitted */\n",
              "  color: var(--sklearn-color-unfitted-level-1);\n",
              "  border: var(--sklearn-color-unfitted-level-1) 1pt solid;\n",
              "}\n",
              "\n",
              "#sk-container-id-4 a.estimator_doc_link.fitted {\n",
              "  /* fitted */\n",
              "  border: var(--sklearn-color-fitted-level-1) 1pt solid;\n",
              "  color: var(--sklearn-color-fitted-level-1);\n",
              "}\n",
              "\n",
              "/* On hover */\n",
              "#sk-container-id-4 a.estimator_doc_link:hover {\n",
              "  /* unfitted */\n",
              "  background-color: var(--sklearn-color-unfitted-level-3);\n",
              "  color: var(--sklearn-color-background);\n",
              "  text-decoration: none;\n",
              "}\n",
              "\n",
              "#sk-container-id-4 a.estimator_doc_link.fitted:hover {\n",
              "  /* fitted */\n",
              "  background-color: var(--sklearn-color-fitted-level-3);\n",
              "}\n",
              "</style><div id=\"sk-container-id-4\" class=\"sk-top-container\"><div class=\"sk-text-repr-fallback\"><pre>CountVectorizer(max_df=0.7, max_features=100, min_df=0.1, ngram_range=(1, 2),\n",
              "                stop_words=&#x27;english&#x27;)</pre><b>In a Jupyter environment, please rerun this cell to show the HTML representation or trust the notebook. <br />On GitHub, the HTML representation is unable to render, please try loading this page with nbviewer.org.</b></div><div class=\"sk-container\" hidden><div class=\"sk-item\"><div class=\"sk-estimator  sk-toggleable\"><input class=\"sk-toggleable__control sk-hidden--visually\" id=\"sk-estimator-id-4\" type=\"checkbox\" checked><label for=\"sk-estimator-id-4\" class=\"sk-toggleable__label  sk-toggleable__label-arrow\"><div><div>CountVectorizer</div></div><div><a class=\"sk-estimator-doc-link \" rel=\"noreferrer\" target=\"_blank\" href=\"https://scikit-learn.org/1.6/modules/generated/sklearn.feature_extraction.text.CountVectorizer.html\">?<span>Documentation for CountVectorizer</span></a><span class=\"sk-estimator-doc-link \">i<span>Not fitted</span></span></div></label><div class=\"sk-toggleable__content \"><pre>CountVectorizer(max_df=0.7, max_features=100, min_df=0.1, ngram_range=(1, 2),\n",
              "                stop_words=&#x27;english&#x27;)</pre></div> </div></div></div></div>"
            ],
            "text/plain": [
              "CountVectorizer(max_df=0.7, max_features=100, min_df=0.1, ngram_range=(1, 2),\n",
              "                stop_words='english')"
            ]
          },
          "execution_count": 101,
          "metadata": {},
          "output_type": "execute_result"
        }
      ],
      "source": [
        "vect_tunned = CountVectorizer(stop_words='english', ngram_range=(1,2), min_df=0.1, max_df=0.7, max_features=100)\n",
        "vect_tunned"
      ]
    },
    {
      "cell_type": "markdown",
      "metadata": {
        "id": "PfblobCSYP01"
      },
      "source": [
        "# **Model Building**"
      ]
    },
    {
      "cell_type": "code",
      "execution_count": 102,
      "metadata": {
        "colab": {
          "base_uri": "https://localhost:8080/"
        },
        "id": "M9-7O1udXmq0",
        "outputId": "01ea5e86-c3d4-4a2e-d2d4-ca8330f0132c"
      },
      "outputs": [
        {
          "data": {
            "text/plain": [
              "array(['positive', 'negative', 'negative', ..., 'negative', 'negative',\n",
              "       'positive'], shape=(3660,), dtype=object)"
            ]
          },
          "execution_count": 102,
          "metadata": {},
          "output_type": "execute_result"
        }
      ],
      "source": [
        "#training SVM model with linear kernel\n",
        "#Support Vector Classification-wrapper around SVM\n",
        "from sklearn.svm import SVC\n",
        "model = SVC(kernel='linear', random_state = 10)\n",
        "model.fit(x_train_dtm, y_train)\n",
        "#predicting output for test data\n",
        "pred = model.predict(x_test_dtm)\n",
        "pred"
      ]
    },
    {
      "cell_type": "code",
      "execution_count": 103,
      "metadata": {
        "colab": {
          "base_uri": "https://localhost:8080/"
        },
        "id": "QNQxYTxAeWXd",
        "outputId": "e50338b7-006e-4b75-cf49-eab82b004d40"
      },
      "outputs": [
        {
          "data": {
            "text/plain": [
              "0.7729508196721312"
            ]
          },
          "execution_count": 103,
          "metadata": {},
          "output_type": "execute_result"
        }
      ],
      "source": [
        "#accuracy score\n",
        "accuracy_score(y_test,pred)"
      ]
    },
    {
      "cell_type": "code",
      "execution_count": 104,
      "metadata": {
        "colab": {
          "base_uri": "https://localhost:8080/"
        },
        "id": "AWIC_yglZHiq",
        "outputId": "e349eecb-94b5-43c4-9f04-2ba358257f96"
      },
      "outputs": [
        {
          "data": {
            "text/plain": [
              "array([[2026,  237,   77],\n",
              "       [ 263,  397,   78],\n",
              "       [ 104,   72,  406]])"
            ]
          },
          "execution_count": 104,
          "metadata": {},
          "output_type": "execute_result"
        }
      ],
      "source": [
        "#building confusion matrix\n",
        "cm = confusion_matrix(y_test, pred)\n",
        "cm"
      ]
    },
    {
      "cell_type": "code",
      "execution_count": 105,
      "metadata": {
        "colab": {
          "base_uri": "https://localhost:8080/"
        },
        "id": "zVorRH37ctkF",
        "outputId": "b4ed05cc-3eb2-488e-826d-1fa489004359"
      },
      "outputs": [
        {
          "name": "stdout",
          "output_type": "stream",
          "text": [
            "              precision    recall  f1-score   support\n",
            "\n",
            "    negative       0.85      0.87      0.86      2340\n",
            "     neutral       0.56      0.54      0.55       738\n",
            "    positive       0.72      0.70      0.71       582\n",
            "\n",
            "    accuracy                           0.77      3660\n",
            "   macro avg       0.71      0.70      0.71      3660\n",
            "weighted avg       0.77      0.77      0.77      3660\n",
            "\n"
          ]
        }
      ],
      "source": [
        "print(classification_report(y_test,pred))"
      ]
    },
    {
      "cell_type": "markdown",
      "metadata": {
        "id": "0EWSAXAPdaGf"
      },
      "source": [
        "* As we you can see above we have plotted the confusion matrix for predicted sentiments and actual sentiments (negative and positive)\n",
        "* SVM Classifier gives us the best accuracy score i.e 91% precision scores according to the classification report.\n",
        "* The confusion matrix shows the TP,TN,FP,FN for sentiments(negative, positive)"
      ]
    },
    {
      "cell_type": "code",
      "execution_count": 106,
      "metadata": {},
      "outputs": [
        {
          "name": "stdout",
          "output_type": "stream",
          "text": [
            "Model and vectorizer saved successfully ✅\n"
          ]
        }
      ],
      "source": [
        "import pickle\n",
        "\n",
        "# Save trained SVM model\n",
        "with open(\"sentiment_model.pkl\", \"wb\") as f:\n",
        "    pickle.dump(model, f)\n",
        "\n",
        "# Save CountVectorizer\n",
        "with open(\"vectorizer.pkl\", \"wb\") as f:\n",
        "    pickle.dump(vect, f)\n",
        "\n",
        "print(\"Model and vectorizer saved successfully ✅\")\n"
      ]
    },
    {
      "cell_type": "code",
      "execution_count": 107,
      "metadata": {},
      "outputs": [
        {
          "ename": "KeyboardInterrupt",
          "evalue": "",
          "output_type": "error",
          "traceback": [
            "\u001b[1;31m---------------------------------------------------------------------------\u001b[0m",
            "\u001b[1;31mKeyboardInterrupt\u001b[0m                         Traceback (most recent call last)",
            "Cell \u001b[1;32mIn[107], line 7\u001b[0m\n\u001b[0;32m      4\u001b[0m model \u001b[38;5;241m=\u001b[39m RandomForestClassifier(n_estimators\u001b[38;5;241m=\u001b[39m\u001b[38;5;241m100\u001b[39m, random_state\u001b[38;5;241m=\u001b[39m\u001b[38;5;241m10\u001b[39m)\n\u001b[0;32m      6\u001b[0m \u001b[38;5;66;03m# Train the model\u001b[39;00m\n\u001b[1;32m----> 7\u001b[0m \u001b[43mmodel\u001b[49m\u001b[38;5;241;43m.\u001b[39;49m\u001b[43mfit\u001b[49m\u001b[43m(\u001b[49m\u001b[43mx_train_dtm\u001b[49m\u001b[43m,\u001b[49m\u001b[43m \u001b[49m\u001b[43my_train\u001b[49m\u001b[43m)\u001b[49m\n\u001b[0;32m      9\u001b[0m \u001b[38;5;66;03m# Predict on test data\u001b[39;00m\n\u001b[0;32m     10\u001b[0m pred \u001b[38;5;241m=\u001b[39m model\u001b[38;5;241m.\u001b[39mpredict(x_test_dtm)\n",
            "File \u001b[1;32m~\\AppData\\Roaming\\Python\\Python310\\site-packages\\sklearn\\base.py:1389\u001b[0m, in \u001b[0;36m_fit_context.<locals>.decorator.<locals>.wrapper\u001b[1;34m(estimator, *args, **kwargs)\u001b[0m\n\u001b[0;32m   1382\u001b[0m     estimator\u001b[38;5;241m.\u001b[39m_validate_params()\n\u001b[0;32m   1384\u001b[0m \u001b[38;5;28;01mwith\u001b[39;00m config_context(\n\u001b[0;32m   1385\u001b[0m     skip_parameter_validation\u001b[38;5;241m=\u001b[39m(\n\u001b[0;32m   1386\u001b[0m         prefer_skip_nested_validation \u001b[38;5;129;01mor\u001b[39;00m global_skip_validation\n\u001b[0;32m   1387\u001b[0m     )\n\u001b[0;32m   1388\u001b[0m ):\n\u001b[1;32m-> 1389\u001b[0m     \u001b[38;5;28;01mreturn\u001b[39;00m fit_method(estimator, \u001b[38;5;241m*\u001b[39margs, \u001b[38;5;241m*\u001b[39m\u001b[38;5;241m*\u001b[39mkwargs)\n",
            "File \u001b[1;32m~\\AppData\\Roaming\\Python\\Python310\\site-packages\\sklearn\\ensemble\\_forest.py:487\u001b[0m, in \u001b[0;36mBaseForest.fit\u001b[1;34m(self, X, y, sample_weight)\u001b[0m\n\u001b[0;32m    476\u001b[0m trees \u001b[38;5;241m=\u001b[39m [\n\u001b[0;32m    477\u001b[0m     \u001b[38;5;28mself\u001b[39m\u001b[38;5;241m.\u001b[39m_make_estimator(append\u001b[38;5;241m=\u001b[39m\u001b[38;5;28;01mFalse\u001b[39;00m, random_state\u001b[38;5;241m=\u001b[39mrandom_state)\n\u001b[0;32m    478\u001b[0m     \u001b[38;5;28;01mfor\u001b[39;00m i \u001b[38;5;129;01min\u001b[39;00m \u001b[38;5;28mrange\u001b[39m(n_more_estimators)\n\u001b[0;32m    479\u001b[0m ]\n\u001b[0;32m    481\u001b[0m \u001b[38;5;66;03m# Parallel loop: we prefer the threading backend as the Cython code\u001b[39;00m\n\u001b[0;32m    482\u001b[0m \u001b[38;5;66;03m# for fitting the trees is internally releasing the Python GIL\u001b[39;00m\n\u001b[0;32m    483\u001b[0m \u001b[38;5;66;03m# making threading more efficient than multiprocessing in\u001b[39;00m\n\u001b[0;32m    484\u001b[0m \u001b[38;5;66;03m# that case. However, for joblib 0.12+ we respect any\u001b[39;00m\n\u001b[0;32m    485\u001b[0m \u001b[38;5;66;03m# parallel_backend contexts set at a higher level,\u001b[39;00m\n\u001b[0;32m    486\u001b[0m \u001b[38;5;66;03m# since correctness does not rely on using threads.\u001b[39;00m\n\u001b[1;32m--> 487\u001b[0m trees \u001b[38;5;241m=\u001b[39m \u001b[43mParallel\u001b[49m\u001b[43m(\u001b[49m\n\u001b[0;32m    488\u001b[0m \u001b[43m    \u001b[49m\u001b[43mn_jobs\u001b[49m\u001b[38;5;241;43m=\u001b[39;49m\u001b[38;5;28;43mself\u001b[39;49m\u001b[38;5;241;43m.\u001b[39;49m\u001b[43mn_jobs\u001b[49m\u001b[43m,\u001b[49m\n\u001b[0;32m    489\u001b[0m \u001b[43m    \u001b[49m\u001b[43mverbose\u001b[49m\u001b[38;5;241;43m=\u001b[39;49m\u001b[38;5;28;43mself\u001b[39;49m\u001b[38;5;241;43m.\u001b[39;49m\u001b[43mverbose\u001b[49m\u001b[43m,\u001b[49m\n\u001b[0;32m    490\u001b[0m \u001b[43m    \u001b[49m\u001b[43mprefer\u001b[49m\u001b[38;5;241;43m=\u001b[39;49m\u001b[38;5;124;43m\"\u001b[39;49m\u001b[38;5;124;43mthreads\u001b[39;49m\u001b[38;5;124;43m\"\u001b[39;49m\u001b[43m,\u001b[49m\n\u001b[0;32m    491\u001b[0m \u001b[43m\u001b[49m\u001b[43m)\u001b[49m\u001b[43m(\u001b[49m\n\u001b[0;32m    492\u001b[0m \u001b[43m    \u001b[49m\u001b[43mdelayed\u001b[49m\u001b[43m(\u001b[49m\u001b[43m_parallel_build_trees\u001b[49m\u001b[43m)\u001b[49m\u001b[43m(\u001b[49m\n\u001b[0;32m    493\u001b[0m \u001b[43m        \u001b[49m\u001b[43mt\u001b[49m\u001b[43m,\u001b[49m\n\u001b[0;32m    494\u001b[0m \u001b[43m        \u001b[49m\u001b[38;5;28;43mself\u001b[39;49m\u001b[38;5;241;43m.\u001b[39;49m\u001b[43mbootstrap\u001b[49m\u001b[43m,\u001b[49m\n\u001b[0;32m    495\u001b[0m \u001b[43m        \u001b[49m\u001b[43mX\u001b[49m\u001b[43m,\u001b[49m\n\u001b[0;32m    496\u001b[0m \u001b[43m        \u001b[49m\u001b[43my\u001b[49m\u001b[43m,\u001b[49m\n\u001b[0;32m    497\u001b[0m \u001b[43m        \u001b[49m\u001b[43msample_weight\u001b[49m\u001b[43m,\u001b[49m\n\u001b[0;32m    498\u001b[0m \u001b[43m        \u001b[49m\u001b[43mi\u001b[49m\u001b[43m,\u001b[49m\n\u001b[0;32m    499\u001b[0m \u001b[43m        \u001b[49m\u001b[38;5;28;43mlen\u001b[39;49m\u001b[43m(\u001b[49m\u001b[43mtrees\u001b[49m\u001b[43m)\u001b[49m\u001b[43m,\u001b[49m\n\u001b[0;32m    500\u001b[0m \u001b[43m        \u001b[49m\u001b[43mverbose\u001b[49m\u001b[38;5;241;43m=\u001b[39;49m\u001b[38;5;28;43mself\u001b[39;49m\u001b[38;5;241;43m.\u001b[39;49m\u001b[43mverbose\u001b[49m\u001b[43m,\u001b[49m\n\u001b[0;32m    501\u001b[0m \u001b[43m        \u001b[49m\u001b[43mclass_weight\u001b[49m\u001b[38;5;241;43m=\u001b[39;49m\u001b[38;5;28;43mself\u001b[39;49m\u001b[38;5;241;43m.\u001b[39;49m\u001b[43mclass_weight\u001b[49m\u001b[43m,\u001b[49m\n\u001b[0;32m    502\u001b[0m \u001b[43m        \u001b[49m\u001b[43mn_samples_bootstrap\u001b[49m\u001b[38;5;241;43m=\u001b[39;49m\u001b[43mn_samples_bootstrap\u001b[49m\u001b[43m,\u001b[49m\n\u001b[0;32m    503\u001b[0m \u001b[43m        \u001b[49m\u001b[43mmissing_values_in_feature_mask\u001b[49m\u001b[38;5;241;43m=\u001b[39;49m\u001b[43mmissing_values_in_feature_mask\u001b[49m\u001b[43m,\u001b[49m\n\u001b[0;32m    504\u001b[0m \u001b[43m    \u001b[49m\u001b[43m)\u001b[49m\n\u001b[0;32m    505\u001b[0m \u001b[43m    \u001b[49m\u001b[38;5;28;43;01mfor\u001b[39;49;00m\u001b[43m \u001b[49m\u001b[43mi\u001b[49m\u001b[43m,\u001b[49m\u001b[43m \u001b[49m\u001b[43mt\u001b[49m\u001b[43m \u001b[49m\u001b[38;5;129;43;01min\u001b[39;49;00m\u001b[43m \u001b[49m\u001b[38;5;28;43menumerate\u001b[39;49m\u001b[43m(\u001b[49m\u001b[43mtrees\u001b[49m\u001b[43m)\u001b[49m\n\u001b[0;32m    506\u001b[0m \u001b[43m\u001b[49m\u001b[43m)\u001b[49m\n\u001b[0;32m    508\u001b[0m \u001b[38;5;66;03m# Collect newly grown trees\u001b[39;00m\n\u001b[0;32m    509\u001b[0m \u001b[38;5;28mself\u001b[39m\u001b[38;5;241m.\u001b[39mestimators_\u001b[38;5;241m.\u001b[39mextend(trees)\n",
            "File \u001b[1;32m~\\AppData\\Roaming\\Python\\Python310\\site-packages\\sklearn\\utils\\parallel.py:77\u001b[0m, in \u001b[0;36mParallel.__call__\u001b[1;34m(self, iterable)\u001b[0m\n\u001b[0;32m     72\u001b[0m config \u001b[38;5;241m=\u001b[39m get_config()\n\u001b[0;32m     73\u001b[0m iterable_with_config \u001b[38;5;241m=\u001b[39m (\n\u001b[0;32m     74\u001b[0m     (_with_config(delayed_func, config), args, kwargs)\n\u001b[0;32m     75\u001b[0m     \u001b[38;5;28;01mfor\u001b[39;00m delayed_func, args, kwargs \u001b[38;5;129;01min\u001b[39;00m iterable\n\u001b[0;32m     76\u001b[0m )\n\u001b[1;32m---> 77\u001b[0m \u001b[38;5;28;01mreturn\u001b[39;00m \u001b[38;5;28;43msuper\u001b[39;49m\u001b[43m(\u001b[49m\u001b[43m)\u001b[49m\u001b[38;5;241;43m.\u001b[39;49m\u001b[38;5;21;43m__call__\u001b[39;49m\u001b[43m(\u001b[49m\u001b[43miterable_with_config\u001b[49m\u001b[43m)\u001b[49m\n",
            "File \u001b[1;32m~\\AppData\\Roaming\\Python\\Python310\\site-packages\\joblib\\parallel.py:1986\u001b[0m, in \u001b[0;36mParallel.__call__\u001b[1;34m(self, iterable)\u001b[0m\n\u001b[0;32m   1984\u001b[0m     output \u001b[38;5;241m=\u001b[39m \u001b[38;5;28mself\u001b[39m\u001b[38;5;241m.\u001b[39m_get_sequential_output(iterable)\n\u001b[0;32m   1985\u001b[0m     \u001b[38;5;28mnext\u001b[39m(output)\n\u001b[1;32m-> 1986\u001b[0m     \u001b[38;5;28;01mreturn\u001b[39;00m output \u001b[38;5;28;01mif\u001b[39;00m \u001b[38;5;28mself\u001b[39m\u001b[38;5;241m.\u001b[39mreturn_generator \u001b[38;5;28;01melse\u001b[39;00m \u001b[38;5;28;43mlist\u001b[39;49m\u001b[43m(\u001b[49m\u001b[43moutput\u001b[49m\u001b[43m)\u001b[49m\n\u001b[0;32m   1988\u001b[0m \u001b[38;5;66;03m# Let's create an ID that uniquely identifies the current call. If the\u001b[39;00m\n\u001b[0;32m   1989\u001b[0m \u001b[38;5;66;03m# call is interrupted early and that the same instance is immediately\u001b[39;00m\n\u001b[0;32m   1990\u001b[0m \u001b[38;5;66;03m# reused, this id will be used to prevent workers that were\u001b[39;00m\n\u001b[0;32m   1991\u001b[0m \u001b[38;5;66;03m# concurrently finalizing a task from the previous call to run the\u001b[39;00m\n\u001b[0;32m   1992\u001b[0m \u001b[38;5;66;03m# callback.\u001b[39;00m\n\u001b[0;32m   1993\u001b[0m \u001b[38;5;28;01mwith\u001b[39;00m \u001b[38;5;28mself\u001b[39m\u001b[38;5;241m.\u001b[39m_lock:\n",
            "File \u001b[1;32m~\\AppData\\Roaming\\Python\\Python310\\site-packages\\joblib\\parallel.py:1914\u001b[0m, in \u001b[0;36mParallel._get_sequential_output\u001b[1;34m(self, iterable)\u001b[0m\n\u001b[0;32m   1912\u001b[0m \u001b[38;5;28mself\u001b[39m\u001b[38;5;241m.\u001b[39mn_dispatched_batches \u001b[38;5;241m+\u001b[39m\u001b[38;5;241m=\u001b[39m \u001b[38;5;241m1\u001b[39m\n\u001b[0;32m   1913\u001b[0m \u001b[38;5;28mself\u001b[39m\u001b[38;5;241m.\u001b[39mn_dispatched_tasks \u001b[38;5;241m+\u001b[39m\u001b[38;5;241m=\u001b[39m \u001b[38;5;241m1\u001b[39m\n\u001b[1;32m-> 1914\u001b[0m res \u001b[38;5;241m=\u001b[39m func(\u001b[38;5;241m*\u001b[39margs, \u001b[38;5;241m*\u001b[39m\u001b[38;5;241m*\u001b[39mkwargs)\n\u001b[0;32m   1915\u001b[0m \u001b[38;5;28mself\u001b[39m\u001b[38;5;241m.\u001b[39mn_completed_tasks \u001b[38;5;241m+\u001b[39m\u001b[38;5;241m=\u001b[39m \u001b[38;5;241m1\u001b[39m\n\u001b[0;32m   1916\u001b[0m \u001b[38;5;28mself\u001b[39m\u001b[38;5;241m.\u001b[39mprint_progress()\n",
            "File \u001b[1;32m~\\AppData\\Roaming\\Python\\Python310\\site-packages\\sklearn\\utils\\parallel.py:139\u001b[0m, in \u001b[0;36m_FuncWrapper.__call__\u001b[1;34m(self, *args, **kwargs)\u001b[0m\n\u001b[0;32m    137\u001b[0m     config \u001b[38;5;241m=\u001b[39m {}\n\u001b[0;32m    138\u001b[0m \u001b[38;5;28;01mwith\u001b[39;00m config_context(\u001b[38;5;241m*\u001b[39m\u001b[38;5;241m*\u001b[39mconfig):\n\u001b[1;32m--> 139\u001b[0m     \u001b[38;5;28;01mreturn\u001b[39;00m \u001b[38;5;28mself\u001b[39m\u001b[38;5;241m.\u001b[39mfunction(\u001b[38;5;241m*\u001b[39margs, \u001b[38;5;241m*\u001b[39m\u001b[38;5;241m*\u001b[39mkwargs)\n",
            "File \u001b[1;32m~\\AppData\\Roaming\\Python\\Python310\\site-packages\\sklearn\\ensemble\\_forest.py:189\u001b[0m, in \u001b[0;36m_parallel_build_trees\u001b[1;34m(tree, bootstrap, X, y, sample_weight, tree_idx, n_trees, verbose, class_weight, n_samples_bootstrap, missing_values_in_feature_mask)\u001b[0m\n\u001b[0;32m    186\u001b[0m     \u001b[38;5;28;01melif\u001b[39;00m class_weight \u001b[38;5;241m==\u001b[39m \u001b[38;5;124m\"\u001b[39m\u001b[38;5;124mbalanced_subsample\u001b[39m\u001b[38;5;124m\"\u001b[39m:\n\u001b[0;32m    187\u001b[0m         curr_sample_weight \u001b[38;5;241m*\u001b[39m\u001b[38;5;241m=\u001b[39m compute_sample_weight(\u001b[38;5;124m\"\u001b[39m\u001b[38;5;124mbalanced\u001b[39m\u001b[38;5;124m\"\u001b[39m, y, indices\u001b[38;5;241m=\u001b[39mindices)\n\u001b[1;32m--> 189\u001b[0m     \u001b[43mtree\u001b[49m\u001b[38;5;241;43m.\u001b[39;49m\u001b[43m_fit\u001b[49m\u001b[43m(\u001b[49m\n\u001b[0;32m    190\u001b[0m \u001b[43m        \u001b[49m\u001b[43mX\u001b[49m\u001b[43m,\u001b[49m\n\u001b[0;32m    191\u001b[0m \u001b[43m        \u001b[49m\u001b[43my\u001b[49m\u001b[43m,\u001b[49m\n\u001b[0;32m    192\u001b[0m \u001b[43m        \u001b[49m\u001b[43msample_weight\u001b[49m\u001b[38;5;241;43m=\u001b[39;49m\u001b[43mcurr_sample_weight\u001b[49m\u001b[43m,\u001b[49m\n\u001b[0;32m    193\u001b[0m \u001b[43m        \u001b[49m\u001b[43mcheck_input\u001b[49m\u001b[38;5;241;43m=\u001b[39;49m\u001b[38;5;28;43;01mFalse\u001b[39;49;00m\u001b[43m,\u001b[49m\n\u001b[0;32m    194\u001b[0m \u001b[43m        \u001b[49m\u001b[43mmissing_values_in_feature_mask\u001b[49m\u001b[38;5;241;43m=\u001b[39;49m\u001b[43mmissing_values_in_feature_mask\u001b[49m\u001b[43m,\u001b[49m\n\u001b[0;32m    195\u001b[0m \u001b[43m    \u001b[49m\u001b[43m)\u001b[49m\n\u001b[0;32m    196\u001b[0m \u001b[38;5;28;01melse\u001b[39;00m:\n\u001b[0;32m    197\u001b[0m     tree\u001b[38;5;241m.\u001b[39m_fit(\n\u001b[0;32m    198\u001b[0m         X,\n\u001b[0;32m    199\u001b[0m         y,\n\u001b[1;32m   (...)\u001b[0m\n\u001b[0;32m    202\u001b[0m         missing_values_in_feature_mask\u001b[38;5;241m=\u001b[39mmissing_values_in_feature_mask,\n\u001b[0;32m    203\u001b[0m     )\n",
            "File \u001b[1;32m~\\AppData\\Roaming\\Python\\Python310\\site-packages\\sklearn\\tree\\_classes.py:472\u001b[0m, in \u001b[0;36mBaseDecisionTree._fit\u001b[1;34m(self, X, y, sample_weight, check_input, missing_values_in_feature_mask)\u001b[0m\n\u001b[0;32m    461\u001b[0m \u001b[38;5;28;01melse\u001b[39;00m:\n\u001b[0;32m    462\u001b[0m     builder \u001b[38;5;241m=\u001b[39m BestFirstTreeBuilder(\n\u001b[0;32m    463\u001b[0m         splitter,\n\u001b[0;32m    464\u001b[0m         min_samples_split,\n\u001b[1;32m   (...)\u001b[0m\n\u001b[0;32m    469\u001b[0m         \u001b[38;5;28mself\u001b[39m\u001b[38;5;241m.\u001b[39mmin_impurity_decrease,\n\u001b[0;32m    470\u001b[0m     )\n\u001b[1;32m--> 472\u001b[0m \u001b[43mbuilder\u001b[49m\u001b[38;5;241;43m.\u001b[39;49m\u001b[43mbuild\u001b[49m\u001b[43m(\u001b[49m\u001b[38;5;28;43mself\u001b[39;49m\u001b[38;5;241;43m.\u001b[39;49m\u001b[43mtree_\u001b[49m\u001b[43m,\u001b[49m\u001b[43m \u001b[49m\u001b[43mX\u001b[49m\u001b[43m,\u001b[49m\u001b[43m \u001b[49m\u001b[43my\u001b[49m\u001b[43m,\u001b[49m\u001b[43m \u001b[49m\u001b[43msample_weight\u001b[49m\u001b[43m,\u001b[49m\u001b[43m \u001b[49m\u001b[43mmissing_values_in_feature_mask\u001b[49m\u001b[43m)\u001b[49m\n\u001b[0;32m    474\u001b[0m \u001b[38;5;28;01mif\u001b[39;00m \u001b[38;5;28mself\u001b[39m\u001b[38;5;241m.\u001b[39mn_outputs_ \u001b[38;5;241m==\u001b[39m \u001b[38;5;241m1\u001b[39m \u001b[38;5;129;01mand\u001b[39;00m is_classifier(\u001b[38;5;28mself\u001b[39m):\n\u001b[0;32m    475\u001b[0m     \u001b[38;5;28mself\u001b[39m\u001b[38;5;241m.\u001b[39mn_classes_ \u001b[38;5;241m=\u001b[39m \u001b[38;5;28mself\u001b[39m\u001b[38;5;241m.\u001b[39mn_classes_[\u001b[38;5;241m0\u001b[39m]\n",
            "\u001b[1;31mKeyboardInterrupt\u001b[0m: "
          ]
        }
      ],
      "source": [
        "from sklearn.ensemble import RandomForestClassifier\n",
        "\n",
        "# Initialize Random Forest model\n",
        "model = RandomForestClassifier(n_estimators=100, random_state=10)\n",
        "\n",
        "# Train the model\n",
        "model.fit(x_train_dtm, y_train)\n",
        "\n",
        "# Predict on test data\n",
        "pred = model.predict(x_test_dtm)\n",
        "\n",
        "# Output predictions\n",
        "pred\n"
      ]
    },
    {
      "cell_type": "code",
      "execution_count": null,
      "metadata": {},
      "outputs": [
        {
          "data": {
            "text/plain": [
              "0.7672131147540984"
            ]
          },
          "execution_count": 53,
          "metadata": {},
          "output_type": "execute_result"
        }
      ],
      "source": [
        "accuracy_score(y_test,pred)"
      ]
    },
    {
      "cell_type": "code",
      "execution_count": null,
      "metadata": {
        "colab": {
          "base_uri": "https://localhost:8080/"
        },
        "id": "2NpMmpXw7xiB",
        "outputId": "9f1a55a4-a30c-4858-804f-348fbc8b1efc"
      },
      "outputs": [
        {
          "name": "stdout",
          "output_type": "stream",
          "text": [
            "Defaulting to user installation because normal site-packages is not writeable\n",
            "Requirement already satisfied: gradio in c:\\users\\hp\\appdata\\roaming\\python\\python310\\site-packages (6.2.0)\n",
            "Requirement already satisfied: aiofiles<25.0,>=22.0 in c:\\users\\hp\\appdata\\roaming\\python\\python310\\site-packages (from gradio) (24.1.0)\n",
            "Requirement already satisfied: anyio<5.0,>=3.0 in c:\\users\\hp\\appdata\\roaming\\python\\python310\\site-packages (from gradio) (4.10.0)\n",
            "Requirement already satisfied: brotli>=1.1.0 in c:\\users\\hp\\appdata\\roaming\\python\\python310\\site-packages (from gradio) (1.2.0)\n",
            "Requirement already satisfied: fastapi<1.0,>=0.115.2 in c:\\users\\hp\\appdata\\roaming\\python\\python310\\site-packages (from gradio) (0.125.0)\n",
            "Requirement already satisfied: ffmpy in c:\\users\\hp\\appdata\\roaming\\python\\python310\\site-packages (from gradio) (1.0.0)\n",
            "Requirement already satisfied: gradio-client==2.0.2 in c:\\users\\hp\\appdata\\roaming\\python\\python310\\site-packages (from gradio) (2.0.2)\n",
            "Requirement already satisfied: groovy~=0.1 in c:\\users\\hp\\appdata\\roaming\\python\\python310\\site-packages (from gradio) (0.1.2)\n",
            "Requirement already satisfied: httpx<1.0,>=0.24.1 in c:\\users\\hp\\appdata\\roaming\\python\\python310\\site-packages (from gradio) (0.28.1)\n",
            "Requirement already satisfied: huggingface-hub<2.0,>=0.33.5 in c:\\users\\hp\\appdata\\roaming\\python\\python310\\site-packages (from gradio) (0.34.4)\n",
            "Requirement already satisfied: jinja2<4.0 in c:\\users\\hp\\appdata\\roaming\\python\\python310\\site-packages (from gradio) (3.1.6)\n",
            "Requirement already satisfied: markupsafe<4.0,>=2.0 in c:\\users\\hp\\appdata\\roaming\\python\\python310\\site-packages (from gradio) (3.0.3)\n",
            "Requirement already satisfied: numpy<3.0,>=1.0 in c:\\users\\hp\\appdata\\roaming\\python\\python310\\site-packages (from gradio) (2.2.6)\n",
            "Requirement already satisfied: orjson~=3.0 in c:\\users\\hp\\appdata\\roaming\\python\\python310\\site-packages (from gradio) (3.11.5)\n",
            "Requirement already satisfied: packaging in c:\\users\\hp\\appdata\\roaming\\python\\python310\\site-packages (from gradio) (23.0)\n",
            "Requirement already satisfied: pandas<3.0,>=1.0 in c:\\users\\hp\\appdata\\roaming\\python\\python310\\site-packages (from gradio) (2.3.2)\n",
            "Requirement already satisfied: pillow<13.0,>=8.0 in c:\\users\\hp\\appdata\\roaming\\python\\python310\\site-packages (from gradio) (11.0.0)\n",
            "Requirement already satisfied: pydantic<=3.0,>=2.0 in c:\\users\\hp\\appdata\\roaming\\python\\python310\\site-packages (from gradio) (2.11.7)\n",
            "Requirement already satisfied: pydub in c:\\users\\hp\\appdata\\roaming\\python\\python310\\site-packages (from gradio) (0.25.1)\n",
            "Requirement already satisfied: python-multipart>=0.0.18 in c:\\users\\hp\\appdata\\roaming\\python\\python310\\site-packages (from gradio) (0.0.21)\n",
            "Requirement already satisfied: pyyaml<7.0,>=5.0 in c:\\users\\hp\\appdata\\roaming\\python\\python310\\site-packages (from gradio) (6.0.2)\n",
            "Requirement already satisfied: safehttpx<0.2.0,>=0.1.7 in c:\\users\\hp\\appdata\\roaming\\python\\python310\\site-packages (from gradio) (0.1.7)\n",
            "Requirement already satisfied: semantic-version~=2.0 in c:\\users\\hp\\appdata\\roaming\\python\\python310\\site-packages (from gradio) (2.10.0)\n",
            "Requirement already satisfied: starlette<1.0,>=0.40.0 in c:\\users\\hp\\appdata\\roaming\\python\\python310\\site-packages (from gradio) (0.47.3)\n",
            "Requirement already satisfied: tomlkit<0.14.0,>=0.12.0 in c:\\users\\hp\\appdata\\roaming\\python\\python310\\site-packages (from gradio) (0.13.3)\n",
            "Requirement already satisfied: typer<1.0,>=0.12 in c:\\users\\hp\\appdata\\roaming\\python\\python310\\site-packages (from gradio) (0.20.0)\n",
            "Requirement already satisfied: typing-extensions~=4.0 in c:\\users\\hp\\appdata\\roaming\\python\\python310\\site-packages (from gradio) (4.15.0)\n",
            "Requirement already satisfied: uvicorn>=0.14.0 in c:\\users\\hp\\appdata\\roaming\\python\\python310\\site-packages (from gradio) (0.35.0)\n",
            "Requirement already satisfied: fsspec in c:\\users\\hp\\appdata\\roaming\\python\\python310\\site-packages (from gradio-client==2.0.2->gradio) (2025.7.0)\n",
            "Requirement already satisfied: exceptiongroup>=1.0.2 in c:\\users\\hp\\appdata\\roaming\\python\\python310\\site-packages (from anyio<5.0,>=3.0->gradio) (1.3.0)\n",
            "Requirement already satisfied: idna>=2.8 in c:\\users\\hp\\appdata\\roaming\\python\\python310\\site-packages (from anyio<5.0,>=3.0->gradio) (3.11)\n",
            "Requirement already satisfied: sniffio>=1.1 in c:\\users\\hp\\appdata\\roaming\\python\\python310\\site-packages (from anyio<5.0,>=3.0->gradio) (1.3.1)\n",
            "Requirement already satisfied: annotated-doc>=0.0.2 in c:\\users\\hp\\appdata\\roaming\\python\\python310\\site-packages (from fastapi<1.0,>=0.115.2->gradio) (0.0.4)\n",
            "Requirement already satisfied: certifi in c:\\users\\hp\\appdata\\roaming\\python\\python310\\site-packages (from httpx<1.0,>=0.24.1->gradio) (2025.11.12)\n",
            "Requirement already satisfied: httpcore==1.* in c:\\users\\hp\\appdata\\roaming\\python\\python310\\site-packages (from httpx<1.0,>=0.24.1->gradio) (1.0.9)\n",
            "Requirement already satisfied: h11>=0.16 in c:\\users\\hp\\appdata\\roaming\\python\\python310\\site-packages (from httpcore==1.*->httpx<1.0,>=0.24.1->gradio) (0.16.0)\n",
            "Requirement already satisfied: filelock in c:\\users\\hp\\appdata\\roaming\\python\\python310\\site-packages (from huggingface-hub<2.0,>=0.33.5->gradio) (3.19.1)\n",
            "Requirement already satisfied: requests in c:\\users\\hp\\appdata\\roaming\\python\\python310\\site-packages (from huggingface-hub<2.0,>=0.33.5->gradio) (2.32.5)\n",
            "Requirement already satisfied: tqdm>=4.42.1 in c:\\users\\hp\\appdata\\roaming\\python\\python310\\site-packages (from huggingface-hub<2.0,>=0.33.5->gradio) (4.67.1)\n",
            "Requirement already satisfied: python-dateutil>=2.8.2 in c:\\users\\hp\\appdata\\roaming\\python\\python310\\site-packages (from pandas<3.0,>=1.0->gradio) (2.9.0.post0)\n",
            "Requirement already satisfied: pytz>=2020.1 in c:\\users\\hp\\appdata\\roaming\\python\\python310\\site-packages (from pandas<3.0,>=1.0->gradio) (2025.2)\n",
            "Requirement already satisfied: tzdata>=2022.7 in c:\\users\\hp\\appdata\\roaming\\python\\python310\\site-packages (from pandas<3.0,>=1.0->gradio) (2025.2)\n",
            "Requirement already satisfied: annotated-types>=0.6.0 in c:\\users\\hp\\appdata\\roaming\\python\\python310\\site-packages (from pydantic<=3.0,>=2.0->gradio) (0.7.0)\n",
            "Requirement already satisfied: pydantic-core==2.33.2 in c:\\users\\hp\\appdata\\roaming\\python\\python310\\site-packages (from pydantic<=3.0,>=2.0->gradio) (2.33.2)\n",
            "Requirement already satisfied: typing-inspection>=0.4.0 in c:\\users\\hp\\appdata\\roaming\\python\\python310\\site-packages (from pydantic<=3.0,>=2.0->gradio) (0.4.1)\n",
            "Requirement already satisfied: click>=8.0.0 in c:\\users\\hp\\appdata\\roaming\\python\\python310\\site-packages (from typer<1.0,>=0.12->gradio) (8.1.8)\n",
            "Requirement already satisfied: shellingham>=1.3.0 in c:\\users\\hp\\appdata\\roaming\\python\\python310\\site-packages (from typer<1.0,>=0.12->gradio) (1.5.4)\n",
            "Requirement already satisfied: rich>=10.11.0 in c:\\users\\hp\\appdata\\roaming\\python\\python310\\site-packages (from typer<1.0,>=0.12->gradio) (13.9.4)\n",
            "Requirement already satisfied: colorama in c:\\users\\hp\\appdata\\roaming\\python\\python310\\site-packages (from click>=8.0.0->typer<1.0,>=0.12->gradio) (0.4.6)\n",
            "Requirement already satisfied: six>=1.5 in c:\\users\\hp\\appdata\\roaming\\python\\python310\\site-packages (from python-dateutil>=2.8.2->pandas<3.0,>=1.0->gradio) (1.17.0)\n",
            "Requirement already satisfied: markdown-it-py>=2.2.0 in c:\\users\\hp\\appdata\\roaming\\python\\python310\\site-packages (from rich>=10.11.0->typer<1.0,>=0.12->gradio) (4.0.0)\n",
            "Requirement already satisfied: pygments<3.0.0,>=2.13.0 in c:\\users\\hp\\appdata\\roaming\\python\\python310\\site-packages (from rich>=10.11.0->typer<1.0,>=0.12->gradio) (2.14.0)\n",
            "Requirement already satisfied: mdurl~=0.1 in c:\\users\\hp\\appdata\\roaming\\python\\python310\\site-packages (from markdown-it-py>=2.2.0->rich>=10.11.0->typer<1.0,>=0.12->gradio) (0.1.2)\n",
            "Requirement already satisfied: charset_normalizer<4,>=2 in c:\\users\\hp\\appdata\\roaming\\python\\python310\\site-packages (from requests->huggingface-hub<2.0,>=0.33.5->gradio) (2.1.1)\n",
            "Requirement already satisfied: urllib3<3,>=1.21.1 in c:\\users\\hp\\appdata\\roaming\\python\\python310\\site-packages (from requests->huggingface-hub<2.0,>=0.33.5->gradio) (2.6.2)\n"
          ]
        },
        {
          "name": "stderr",
          "output_type": "stream",
          "text": [
            "\n",
            "[notice] A new release of pip is available: 25.3 -> 26.0.1\n",
            "[notice] To update, run: python.exe -m pip install --upgrade pip\n"
          ]
        }
      ],
      "source": [
        "!pip install gradio"
      ]
    },
    {
      "cell_type": "code",
      "execution_count": null,
      "metadata": {
        "colab": {
          "base_uri": "https://localhost:8080/"
        },
        "id": "np3I6eCil2D5",
        "outputId": "7c79ea1e-9bdc-48e3-8e09-5bd513c01b4d"
      },
      "outputs": [
        {
          "name": "stderr",
          "output_type": "stream",
          "text": [
            "C:\\Users\\hp\\AppData\\Roaming\\Python\\Python310\\site-packages\\gradio\\interface.py:171: UserWarning: The parameters have been moved from the Blocks constructor to the launch() method in Gradio 6.0: theme. Please pass these parameters to launch() instead.\n",
            "  super().__init__(\n"
          ]
        },
        {
          "name": "stdout",
          "output_type": "stream",
          "text": [
            "* Running on local URL:  http://127.0.0.1:7860\n",
            "* To create a public link, set `share=True` in `launch()`.\n"
          ]
        }
      ],
      "source": [
        "import gradio as gr\n",
        "def Sentiment(tweet):\n",
        "    features=data.clean_tweet\n",
        "    from sklearn.svm import SVC\n",
        "    model = SVC(kernel='linear', random_state = 10)\n",
        "    model.fit(x_train_dtm, y_train)\n",
        "    # predicting output for test data\n",
        "    features=tweet_to_words(tweet)\n",
        "    features =vect.transform([tweet])\n",
        "    pred=model.predict(features)\n",
        "    target=pred\n",
        "    return target\n",
        "demo=gr.Interface(fn=Sentiment,title=\"Sentiment Analysis Using Twitter\",\n",
        "                    theme=gr.themes.Soft(),\n",
        "                  description=''' Sentiment analysis using Twitter involves analyzing tweets to determine the sentiment expressed within them. ''',\n",
        "\n",
        "        inputs=\"text\",outputs=\"text\")\n",
        "demo.launch(debug=True,inline=False,inbrowser=True)"
      ]
    }
  ],
  "metadata": {
    "colab": {
      "provenance": []
    },
    "kaggle": {
      "accelerator": "none",
      "dataSources": [
        {
          "datasetId": 17,
          "sourceId": 742210,
          "sourceType": "datasetVersion"
        },
        {
          "datasetId": 2436653,
          "sourceId": 4122845,
          "sourceType": "datasetVersion"
        }
      ],
      "dockerImageVersionId": 30235,
      "isGpuEnabled": false,
      "isInternetEnabled": false,
      "language": "python",
      "sourceType": "notebook"
    },
    "kernelspec": {
      "display_name": "Python 3",
      "language": "python",
      "name": "python3"
    },
    "language_info": {
      "codemirror_mode": {
        "name": "ipython",
        "version": 3
      },
      "file_extension": ".py",
      "mimetype": "text/x-python",
      "name": "python",
      "nbconvert_exporter": "python",
      "pygments_lexer": "ipython3",
      "version": "3.10.0"
    }
  },
  "nbformat": 4,
  "nbformat_minor": 0
}
