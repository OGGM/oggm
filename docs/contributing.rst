********************
Contributing to OGGM
********************

All contributions, bug reports, bug fixes, documentation improvements,
enhancements and ideas are welcome! OGGM is still in an early development phase,
so most things are not written in stone and can probably be
enhanced/corrected/ameliorated by anyone!

You can report issues or discuss OGGM on the
`issue tracker <https://github.com/OGGM/oggm/issues>`_.

**Copyright note**: this page is a shorter version of the excellent
`pandas <https://pandas.pydata.org/docs/development/contributing.html>`_
documentation.

Automated contributions policy
==============================

Our automated contributions policy is heavily based on the `pandas <https://pandas.pydata.org/docs/development/contributing.html#automated-contributions-policy>`_, `LLVM <https://llvm.org/docs/AIToolPolicy.html>`_ and `NumPy <https://numpy.org/devdocs/dev/contributing.html#automated-contributions-policy>`_ policies.

In short:

- You must disclose you used an automated tool in the contribution, and which one.
- You must fully review and modify the result of the automated tool.
- You must ensure the contribution fully abides by all of OGGM's contribution
  guidelines.
- You must not use AI to speak for you when interacting with the community.
- You must ensure the contribution does not infringe on any existing copyright.

When using AI, please state the tool, model, version, and thinking effort, when
applicable. If you used more than one, make this clear.

Do not use an AI to speak on your behalf: your ideas and opinions should be your
own. If you wish to quote the output of a tool, mark it clearly by wrapping it in triple backticks. 

Translation and grammar are the only exceptions: you are more than welcome to use
AI assistance if English is not your first language or you have accessibility
issues. However, you must still disclose this use.

Working with the code
=====================

Before you contribute, you will need to learn how to work with
GitHub and the OGGM code base.

Version control, Git, and GitHub
--------------------------------

The code is hosted on `GitHub <https://github.com/OGGM/oggm>`_. To
contribute you will need to sign up for a `free GitHub account
<https://github.com/signup/free>`_. We use `Git <https://git-scm.com/>`_ for
version control to allow many people to work together on the project.

Some great resources for learning Git:

* the `Git documentation <https://git-scm.com/doc>`_.

Getting started with Git
------------------------

`GitHub has instructions <https://docs.github.com/en/get-started/quickstart/set-up-git>`__ for
installing git, setting up your SSH key, and configuring git.
All these steps need to be completed before you can work seamlessly between
your local repository and GitHub.

Forking
-------

You will need your own fork to work on the code. Go to the `OGGM project
page <https://github.com/OGGM/oggm>`_ and hit the ``Fork`` button.
You will want to clone your fork to your machine::

    git clone git@github.com:your-GitHub-username/oggm.git oggm-yourname
    cd oggm-yourname
    git remote add upstream https://github.com/OGGM/oggm.git
    git fetch upstream --tags

This creates the directory `oggm-yourname` and connects your repository to
the upstream (main project) oggm repository (with the `your-GitHub-username`
the user name of your GitHub account).

Creating a branch
-----------------

You want your master branch to reflect only production-ready code, so create a
feature branch for making your changes. First ensure it's up-to-date::

    git checkout master
    git pull upstream master --ff-only

Then, create a feature branch for making your changes::

    git checkout -b shiny-new-feature

This changes your working branch from master to the `shiny-new-feature` branch.
Try to keep any changes in this branch specific to one bug or feature. You can
have many feature branches and switch in between them using the ``git checkout``
command.

When you want to update the feature branch with changes in master after you
created the branch, check the section on
:ref:`updating a pull request <contributing.update-pr>`.

.. _contributing.dev_env:

Creating a development environment
----------------------------------

An easy way to create an OGGM development environment is explained in
:doc:`installing-oggm`.


Contributing to the code base
=============================

Code standards
--------------

OGGM uses the `PEP8 <http://www.python.org/dev/peps/pep-0008/>`_ standard.
There are several tools to ensure you abide by this standard,
and some Integrated Development Environment (IDE, for example PyCharm)
will warn you if you don't follow PEP8.

Test-driven development/code writing
------------------------------------

OGGM is serious about testing and strongly encourages contributors to embrace
`test-driven development (TDD) <https://en.wikipedia.org/wiki/Test-driven_development>`_.
Like many packages, OGGM uses the `pytest testing system
<http://doc.pytest.org/en/latest/>`_
and the convenient
extensions in `numpy.testing
<http://docs.scipy.org/doc/numpy/reference/routines.testing.html>`_.


All tests should go into the ``tests`` subdirectory of OGGM.
This folder contains many current examples of tests, and we suggest looking to
these for inspiration.

Running the test suite
~~~~~~~~~~~~~~~~~~~~~~

The tests can then be run directly inside your Git clone by typing::

    pytest .

Running the tests will take several minutes. If everything worked fine, you
should see something like::

    ==== test session starts ====
    platform linux -- Python 3.4.3, pytest-3.0.5, py-1.4.31, pluggy-0.4.0
    rootdir:
    plugins:
    collected 92 items

    oggm/tests/test_graphics.py ..............
    oggm/tests/test_models.py .........s....sssssssssssssssss
    oggm/tests/test_prepro.py ...s................s.s...
    oggm/tests/test_utils.py ...sss..ss.sssss.
    oggm/tests/test_workflow.py ssss

    ===== 57 passed, 35 skipped in 102.50 seconds ====


You can safely ignore deprecation warnings and other
Dynamic Link Library (DLL) messages as long as
the tests end with ``OK``.

Often it is worth running only a subset of tests first around your changes
before running the entire suite.
This is done using one of the following constructs::

    pytest oggm/tests/[test-module].py
    pytest oggm/tests/[test-module].py::[TestClass]
    pytest oggm/tests/[test-module].py::[TestClass]::[test_method]

With `pytest-xdist <https://pytest-xdist.readthedocs.io>`_ installed, the
tests can run in parallel on several cores, for example on 4::

    pytest -n 4 --dist worksteal .

This saves a lot of time for the entire suite or a whole test module, but not
for a few tests: each worker sets up its own test data first. With
``--dist worksteal``, a worker which is done takes over tests waiting for a
busy one, which helps since a few tests take much longer than the others. The tests then
run in no fixed order. To debug a test (e.g. with ``--pdb``), run it
without ``-n``.


Contributing to the documentation
=================================

Contributing to the documentation is of huge value. Something as simple as
rewriting small passages for clarity is a simple but effective way to
contribute.

About the documentation
-----------------------

The documentation is written in **reStructuredText**, which is almost like writing
in plain English, and built using `Sphinx <https://www.sphinx-doc.org/en/master/>`_. The
Sphinx documentation has an excellent `introduction to reST
<https://www.sphinx-doc.org/en/master/usage/restructuredtext/basics.html>`_.
Review the Sphinx docs to perform more
complex changes to the documentation as well.

Some other important things to know about the docs:

- The OGGM documentation consists of two parts: the docstrings in the code
  itself and the docs in this folder ``oggm/docs/``.

  The docstrings *should* provide a clear explanation of the usage of
  individual functions (currently this is not the case everywhere, unfortunately),
  while the ``oggm/docs/`` folder consists of tutorial-like
  overviews per topic together with some other information (what's new,
  installation, etc).

- The docstrings follow the **Numpy Docstring Standard**, which is used widely
  in the Scientific Python community. This standard specifies the format of
  the different sections of the docstring. See `this document
  <https://numpydoc.readthedocs.io/en/latest/format.html#docstring-standard>`_
  for a detailed explanation, or look at some of the existing functions to
  extend it in a similar manner.

- Some pages make use of the `ipython directive
  <https://matplotlib.org/sampledoc/ipython_directive.html>`_ sphinx extension.
  This directive lets you put code in the documentation which will be run
  during the doc build.


How to build the documentation
------------------------------

Installation
~~~~~~~~~~~~

There are some extra requirements to build the docs: you will need to
have ``sphinx``, ``sphinx-togglebutton``, ``sphinx-book-theme``,
``sphinx-reredirects``, ``numpydoc`` and ``ipython`` installed.

If you have a conda environment named ``oggm_env``, you can install the extra
requirements with::

      mamba install -c conda-forge sphinx ipython numpydoc sphinx-book-theme sphinx-reredirects sphinx-togglebutton

If you don't have an oggm installation yet, download (or clone) the latest version
of the oggm repository.
From the repository's root folder, activate conda if necessary and then,
from your `base` environment, run ``mamba env create -f docs/environment.yml``
(or ``conda env create -f docs/environment.yml``). To activate the environment,
type: ``conda activate oggm_docs``.

Building the documentation
~~~~~~~~~~~~~~~~~~~~~~~~~~

So how do you build the docs? Navigate to your local
``oggm/docs/`` directory in the console and run::

    make html

Then you can find the HTML output in the folder ``oggm/docs/_build/html/``.

The first time you build the docs, it will take quite a while because it has to
run all the code examples and build all the generated docstring pages.
In subsequent evocations, sphinx will try to only build the pages that have
been modified.

If you want to do a full clean build, do::

    make clean
    make html

Open the following file in a web browser to see the full documentation you
just built::

    oggm/docs/_build/html/index.html

If you performed some changes in the documentation or even created new pages/sections (the ``.rst`` files),
you'll have the satisfaction of seeing your new and improved documentation!


Contributing your changes
=========================

Committing your code
--------------------

Keep style fixes to a separate commit to make your pull request more readable.

Once you've made changes, you can see them by typing::

    git status

For files you intended to modify or add, run::

    git add path/to/file-to-be-added-or-changed.py

Running ``git status`` again should display::

    On branch shiny-new-feature

         modified:   /relative/path/to/file-to-be-added-or-changed.py

Finally, commit your changes to your local repository with an explanatory message::

    git commit -a -m 'added shiny feature'

You can make as many commits as you want before submitting your changes to OGGM,
but it is a good idea to keep your commits organised.

Pushing your changes
--------------------

When you want your changes to appear publicly on your GitHub page, push your
forked feature branch's commits::

    git push origin shiny-new-feature

Here ``origin`` is the default name given to your remote repository on GitHub.
You can see the remote repositories::

    git remote -v

If you added the upstream repository as described above you will see something
like::

    origin  git@github.com:yourname/oggm.git (fetch)
    origin  git@github.com:yourname/oggm.git (push)
    upstream        git://github.com/OGGM/oggm.git (fetch)
    upstream        git://github.com/OGGM/oggm.git (push)

Now your code is on GitHub, but it is not yet a part of the OGGM project.
For that to happen, a pull request needs to be submitted on GitHub.

Making a pull request
---------------------

Once you have finished your code changes, make sure that you have followed all
the guidelines outlined in this document regarding code style, tests, and
documentation.

If everything looks good, you are ready to make a pull request. A pull request is how
code from your local repository becomes available to the GitHub community to review
and merge into the project to appear in the next release. To submit a pull request:

#. Navigate to your repository on GitHub
#. Click on the ``Compare & pull request`` button
#. You can then click on ``Commits`` and ``Files Changed`` to make sure everything looks
   okay one last time
#. Complete the checklist template in the body of the pull request and write an
   additional description below the checklist if necessary.
#. Click ``Send Pull Request``.

This request then goes to the repository maintainers, and they will review
the code.

.. _contributing.update-pr:

Updating your pull request
--------------------------

Based on the review you get on your pull request, you will probably need to make
some changes to the code. You can follow the code committing steps again to
address any feedback and update your pull request.

It is also important that updates in the OGGM master branch are reflected in your
pull request. To update your feature branch with changes in the OGGM master
branch, run::

    git checkout shiny-new-feature
    git fetch upstream
    git merge upstream/master

If there are no conflicts (or they could be fixed automatically), a file with a
default commit message will open, and you can simply save and quit this file.

If there are merge conflicts, you need to solve those conflicts. See for example
`resolving a merge conflict using the command line
<https://docs.github.com/en/pull-requests/collaborating-with-pull-requests/addressing-merge-conflicts/resolving-a-merge-conflict-using-the-command-line>`_
for an explanation on how to do this. Once the conflicts are resolved, run:

#. ``git add -u`` to stage any files you've updated;
#. ``git commit`` to finish the merge.

If you have uncommitted changes at the moment you want to update the branch with
master, you will need to ``stash`` them prior to updating (see the
`stash docs <https://git-scm.com/book/en/v2/Git-Tools-Stashing-and-Cleaning>`__).
This will effectively store your changes and they can be reapplied after updating.

After the feature branch has been updated locally, you can now update your pull
request by pushing to the branch on GitHub::

    git push origin shiny-new-feature

Any ``git push`` will automatically update your pull request with your branch's
changes.


Delete your merged branch (optional)
------------------------------------

Once your feature branch is accepted into upstream, you'll probably want to get rid of
the branch. First, merge upstream master into your branch so git knows it is safe to
delete your branch::

    git fetch upstream
    git checkout master
    git merge upstream/master

Then you can just do::

    git branch -d shiny-new-feature

Make sure you use a lower-case ``-d``, or else git won't warn you if your feature
branch has not actually been merged.

The branch will still exist on GitHub, so to delete it there do::

    git push origin --delete shiny-new-feature

