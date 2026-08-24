# Day 18 - Question Type Test Transcript

Generated: 2026-08-24 12:06

---

## 1. [Factual Lookup] What is a decision tree?

**Retrieved sources:**

- [1] score=0.862 page=29 section="2.1. Decision Tree" - "Introduction Decision Trees are a type of Supervised Machine Learning (that is you explain what the input is and what th..."
- [2] score=0.8043 page=36 section="What is a CART in Machine Learning?" - "A  Classification  and  Regression  Tree  (CART)  is  a  predictive  algorithm  used  in machine  learning.  It explains..."
- [3] score=0.8026 page=36 section="Summing up" - "The Classification and regression tree (CART) methodology is one of the oldest and most fundamental algorithms. It is us..."
- [4] score=0.7992 page=33 section="2.1.2.1. Classification Trees" - "A  classification  tree  is  an  algorithm  where  the  target  variable  is  fixed  or  categorical.  The algorithm is ..."
- [5] score=0.7586 page=30 section="2. Regression trees (Continuous data types)" - "Here the decision or the outcome variable is Continuous , e.g. a number like 123. Working Now that we know what a Decisi..."

**Answer:**

A Decision Tree is a type of Supervised Machine Learning where data is continuously split according to a certain parameter. It can be explained by two entities:
* **Decision nodes:** Where the data is split.
* **Leaves:** The decisions or final outcomes.

(Source: page 29, section "2.1. Decision Tree")


---

## 2. [Factual Lookup] What is overfitting in machine learning?

**Retrieved sources:**

- [1] score=0.7484 page=36 section="(i) Overfitting" - "Overfitting occurs when the tree takes into account a lot of noise that exists in the data and comes up with an inaccura..."
- [2] score=0.7296 page=6 section="1.1 What Is Machine Learning?" - "Machine learning is programming computers to optimize a performance criterion using example data  or  past  experience. ..."
- [3] score=0.7177 page=37 section="Terminologies Related to the Regression Analysis:" - "not be present in the dataset, because it creates problem while ranking the most affecting variable. o Underfitting and ..."
- [4] score=0.7058 page=37 section="Regression Analysis in Machine learning" - " to  solve  such  type  of  prediction  problems  in  machine learning, we need regression analysis. Regression is a sup..."
- [5] score=0.6995 page=54 section="2.4. Support Vector Machines" - "Support Vector Machine or SVM is one of the most popular Supervised Learning algorithms, which  is  used  for  Classific..."

**Answer:**

Based on the provided document, overfitting occurs in the following situations:

1. When an algorithm works well with the training dataset but not well with the test dataset (Source: page 37, section "Terminologies Related to the Regression Analysis:").
2. When a tree takes into account a lot of noise that exists in the data, resulting in an inaccurate outcome (Source: page 36, section "(i) Overfitting").


---

## 3. [Inference Required] Why might a decision tree perform poorly on a very small training dataset?

**Retrieved sources:**

- [1] score=0.7988 page=36 section="(iii) Low bias" - "A decision tree that is very complex usually has a low bias. This makes it very difficult for the model to incorporate a..."
- [2] score=0.7441 page=77 section="AdaBoost algorithm" - "le according to these modified probabilities, p t j+1 with replacement, and is used to train d j+1 . This has the effect..."
- [3] score=0.7387 page=74 section="Algorithm" - "at the random forest can run on as many processors as you have available with nearly linear speedup. There is one more n..."
- [4] score=0.7354 page=72 section="# Compute bootstrap samples" - "The output of a decision tree that uses the whole dataset for this is not surprising: it takes the two largest classes, ..."
- [5] score=0.7347 page=75 section="Weaknesses" - "A weakness of random forest algorithms is that when used for regression they cannot predict beyond the range in the trai..."

**Answer:**

I don't have enough information in the provided document to answer this.


---

## 4. [Inference Required] If a model has high bias, what does that suggest about its complexity?

**Retrieved sources:**

- [1] score=0.8029 page=83 section="3.10 Nearest neighbour methods" - "The way to interpret this is that when k is small, so that there are few neighbours considered, the model has  flexibili..."
- [2] score=0.7879 page=36 section="(iii) Low bias" - "A decision tree that is very complex usually has a low bias. This makes it very difficult for the model to incorporate a..."
- [3] score=0.6947 page=77 section="AdaBoost algorithm" - "le according to these modified probabilities, p t j+1 with replacement, and is used to train d j+1 . This has the effect..."
- [4] score=0.6884 page=76 section="Weaknesses" - "The sizes of the models created by random forests may be very large. It may take hundreds of megabytes of memory and may..."
- [5] score=0.685 page=69 section="3.2 Voting" - "which implies that if learners are positively correlated, variance (and error) increase. We can thus view using  differe..."

**Answer:**

It suggests that the model is simple or less flexible. A very complex model usually has low bias, whereas simple base-learners (such as decision stumps) have bias, and having less flexibility leads to more bias.

(Source: page 36, section "(iii) Low bias")
(Source: page 77, section "AdaBoost algorithm")
(Source: page 83, section "3.10 Nearest neighbour methods")


---

## 5. [Cross-Section] How does supervised learning differ from unsupervised learning?

**Retrieved sources:**

- [1] score=0.8363 page=60 section="Advantages of Unsupervised Learning" - "o Unsupervised learning is used for more complex tasks as compared to supervised learning because, in unsupervised learn..."
- [2] score=0.8359 page=60 section="Disadvantages of Unsupervised Learning" - "o Unsupervised learning is intrinsically more difficult than supervised learning as it does not have corresponding outpu..."
- [3] score=0.8306 page=61 section="Disadvantages of Unsupervised Learning" - "| Supervised Learning | Unsupervised Learning | | --- | --- | | Supervised learning algorithms are trained using labeled..."
- [4] score=0.8161 page=58 section="2.5.1. Introduction to clustering" - "![Why use Unsupervised Learning?](images/figure_046.png)..."
- [5] score=0.8031 page=58 section="2.5.1. Introduction to clustering" - "are  trained  using unlabeled dataset and are allowed to act on that data without any supervision. ' Unsupervised  learn..."

**Answer:**

Based on the provided document, supervised learning differs from unsupervised learning in several key ways:

* **Training Data and Input:** Supervised learning algorithms are trained using labeled data (both input and corresponding output are provided). Unsupervised learning algorithms are trained using unlabeled data (only input data is provided) (Source: page 61, section "Disadvantages of Unsupervised Learning").
* **Goal and Function:** The goal of supervised learning is to predict the correct output when given new data. The goal of unsupervised learning is to find hidden patterns, underlying structures, and useful insights from an unknown dataset (Source: page 58, section "2.5.1. Introduction to clustering"; Source: page 61, section "Disadvantages of Unsupervised Learning").
* **Feedback and Supervision:** Supervised learning needs supervision and takes direct feedback to check if predictions are correct. Unsupervised learning requires no supervision and does not take feedback (Source: page 61, section "Disadvantages of Unsupervised Learning").
* **Problem Types:** Supervised learning is categorized into Classification and Regression problems, whereas unsupervised learning is categorized into Clustering and Association problems (Source: page 61, section "Disadvantages of Unsupervised Learning").
* **Accuracy:** Supervised learning produces accurate results, while unsupervised learning results may be less accurate because the algorithms do not know the exact output in advance (Source: page 60, section "Disadvantages of Unsupervised Learning"; Source: page 61, section "Disadvantages of Unsupervised Learning").
* **Closeness to True AI:** Supervised learning is not close to true AI as the model must first be trained on each data type, whereas unsupervised learning is closer to true AI because it learns similarly to how a child learns through daily experiences (Source: page 61, section "Disadvantages of Unsupervised Learning").
* **Algorithms:** Supervised learning includes algorithms such as Linear Regression, Logistic Regression, Support Vector Machine, Decision trees, and Bayesian Logic. Unsupervised learning includes algorithms such as Clustering, KNN, and Apriori algorithm (Source: page 61, section "Disadvantages of Unsupervised Learning").


---

## 6. [Cross-Section] How do decision trees and support vector machines differ as classification approaches?

**Retrieved sources:**

- [1] score=0.7846 page=54 section="2.4. Support Vector Machines" - "Support Vector Machine or SVM is one of the most popular Supervised Learning algorithms, which  is  used  for  Classific..."
- [2] score=0.7593 page=54 section="2.4. Support Vector Machines" - "s are called  as  support  vectors,  and  hence  algorithm  is  termed  as  Support  Vector  Machine Consider  the below..."
- [3] score=0.7521 page=34 section="When to use Classification and Regression Trees" - "Classification  trees  are  used  when  the  dataset  needs  to  be  split  into  classes  which  belong  to  the respon..."
- [4] score=0.7518 page=29 section="2.1. Decision Tree" - "Introduction Decision Trees are a type of Supervised Machine Learning (that is you explain what the input is and what th..."
- [5] score=0.7431 page=4 section="INDEX" - "| UNIT NO | TOPIC | PAGE NO | | --- | --- | --- | |  | Introduction | 1 | |  | Learning Models | 3 | |  | Designing a Le..."

**Answer:**

Based on the provided context, Decision Trees and Support Vector Machines (SVMs) classify data using different mechanisms:

* **Decision Trees** classify data by continuously splitting it according to a parameter. They consist of **decision nodes**, where data is split, and **leaves**, which represent the final outcomes or decisions. Classification trees specifically split datasets into mutually exclusive classes (such as Yes/No, or more than two classes using variants) belonging to a response variable (Source: page 29, section "2.1. Decision Tree"; Source: page 34, section "When to use Classification and Regression Trees").
* **Support Vector Machines (SVM)** classify different categories by using a decision boundary or hyperplane, relying on points called support vectors (Source: page 54, section "2.4. Support Vector Machines").


---

## 7. [No Answer In Docs] What is quantum entanglement?

**Retrieved sources:**

- [1] score=0.5729 page=15 section="1.4.2 Choosing the Target Function" - "ficiently computable by our checkers playing program, we say that it is a nonoperational definition. The goal of learnin..."
- [2] score=0.5573 page=32 section="2.1.1 ID3" - "Remember, here half items belong to one class while other half belong to other. Hence we have perfect randomness. Now we..."
- [3] score=0.5357 page=96 section="4.1.3.2. An Illustrative Example" - " To illustrate the operation of the Q learning algorithm, consider a single action taken by an agent, and the correspon..."
- [4] score=0.533 page=98 section="Theorem Convergence of Q learning for deterministic Markov decision processes." - "Thus, the updated Qn+1(s, a) for any s, a is at most γ times the maximum error in the Ô table, ∆. The largest error in t..."
- [5] score=0.5305 page=30 section="2. Regression trees (Continuous data types)" - "uch  an  event  can  be  predicted  perfectly  since  we  know beforehand that it'll always be heads In other words, thi..."

**Answer:**

I don't have enough information in the provided document to answer this.


---

## 8. [No Answer In Docs] What is the capital of France?

**Retrieved sources:**

- [1] score=0.4112 page=11 section="Manhattan" - "Distance  is  applied  through  the  concept  of neighbours  and  exemplars .  Neighbours  are  points  in proximity wit..."
- [2] score=0.4096 page=11 section="Notes:" - " The centroid represents  the  geometric  centre  of  a  plane  figure,  i.e.,  the  arithmetic  mean position of all t..."
- [3] score=0.4003 page=100 section="Example:" - "Where,..."
- [4] score=0.3998 page=89 section="3.13 Distance Measures" - "![FIGURE 10: The Euclidean and city-block distances between two points.](images/figure_067.png)..."
- [5] score=0.3774 page=62 section="k-means clustering algorithm" - "c'1 = ((167+120+175)/3, (55+32+76)/3) = (154, 54.3) and c'2 = ((113+108)/2, (33+25)/2) = (110.5, 29) Then, we calculate ..."

**Answer:**

I don't have enough information in the provided document to answer this.


---
